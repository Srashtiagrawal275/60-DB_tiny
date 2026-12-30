'use strict';
// One TinyASR language pack in one process: the official WebAssembly build, stored outside this repository (GPL-3.0).
// stdin:  frames of u32le length, u8 kind ('J' JSON command | 'A' f32le 16 kHz mono audio), payload.
// stdout: exactly one JSON line per frame, plus one when the pack has loaded.
const fs = require('fs'), path = require('path'), crypto = require('crypto'), zlib = require('zlib');
const [home, pack, source] = process.argv.slice(2); // source 'stdin': the first frame is the pack's .tzf.gz
const WASM_SHA = '248e159af2ef58c7fbfa7f6258520de76e2c7c246389df0bbe48373ec403c9d3';
const read = n => fs.readFileSync(path.join(home, n));
const sha = b => crypto.createHash('sha256').update(b).digest('hex');
const send = o => fs.writeSync(1, JSON.stringify(o) + '\n');

const wasm = read('tinyasr.wasm');
if (sha(wasm) !== WASM_SHA) throw Error('tinyasr.wasm: unexpected checksum');
const api = new WebAssembly.Instance(new WebAssembly.Module(wasm), {env: {now: () => performance.now() / 1000}}).exports;
const mem = () => Buffer.from(api.memory.buffer); // re-read each time: the buffer changes when memory grows
const str = p => { const m = mem(); return m.toString('utf8', p, m.indexOf(0, p)); };
function put(b) { const p = api.tinyasr_alloc(b.length); b.copy(mem(), p); return p; }
function withStrings(values, fn) {
  const bufs = values.map(v => v ? Buffer.from(v + '\0') : null), ptrs = bufs.map(b => b ? put(b) : 0);
  try { return fn(...ptrs); } finally { ptrs.forEach((p, i) => p && api.tinyasr_dealloc(p, bufs[i].length)); }
}

const known = JSON.parse(read('meta.json')).siblings;
function asset(name, gz = read(name)) {
  const info = known.find(f => f.rfilename === 'models/' + name);
  if (!info || sha(gz) !== info.lfs.sha256) throw Error(name + ': unexpected checksum');
  const raw = zlib.gunzipSync(gz);
  return [put(raw), raw.length];
}
let model, lid, lidCount;
function load(gz) {
  if (pack === 'tinylid') { // language detection only: each audio frame is one clip, answered with probabilities
    const [p, n] = asset('tinylid.bin.gz');
    lid = api.tinylid_load(p, n);
    api.tinyasr_dealloc(p, n);
    if (!lid) throw Error('tinylid could not be loaded');
    lidCount = api.tinylid_num_languages(lid);
  } else {
    const asr = asset(pack + '.tzf.gz', gz), vad = asset('silero_vad.onnx.gz'), err = api.tinyasr_alloc(512);
    model = api.tinyasr_load(...asr, ...vad, err, 512);
    if (!model) throw Error(str(err));
    for (const a of [asr, vad]) api.tinyasr_dealloc(...a);
  }
  send({ready: true, languages: lid
    ? Array.from({length: lidCount}, (_, i) => str(api.tinylid_language(lid, i)))
    : Array.from({length: api.tinyasr_lang_count(model)}, (_, i) => str(api.tinyasr_lang(model, i)))});
}

let job = null; // {live, ptr}
function close() {
  if (job) (job.live ? api.tinyasr_session_free : api.tinyasr_file_free)(job.ptr);
  job = null;
}
function words() {
  const out = [];
  for (let p; (p = api.tinyasr_file_next(job.ptr));) out.push(...JSON.parse(str(p)));
  return out;
}
const lang = () => str((job.live ? api.tinyasr_session_lang : api.tinyasr_file_lang)(job.ptr));

function command(c) {
  if (c.op === 'open') {
    close();
    const live = c.mode === 'live';
    const ptr = withStrings([c.languages], l => live
      ? api.tinyasr_session_new(model, l, 0, api.tinyasr_clock(), c.beam, c.low_cpu ? 1 : 0)
      : api.tinyasr_file_new(model, l, c.beam));
    if (!ptr) throw Error('could not create a session');
    job = {live, ptr};
    if (c.key_terms) withStrings([c.key_terms], t =>
      (live ? api.tinyasr_session_set_context : api.tinyasr_file_set_context)(ptr, t, 0, 0, 0));
    return {ok: true};
  }
  if (c.op === 'finish') {
    if (!job) throw Error('no open session');
    let r;
    if (job.live) r = {events: JSON.parse(str(api.tinyasr_session_finish(job.ptr)))};
    else { api.tinyasr_file_finish(job.ptr); r = {words: words()}; }
    r.language = lang();
    close();
    return r;
  }
  if (c.op === 'close') { close(); return {ok: true}; }
  throw Error('unknown op');
}
function detect(b) {
  const p = put(b), out = api.tinyasr_alloc(lidCount * 4);
  try {
    if (api.tinylid_predict(lid, p, b.length / 4, 16000, 0, out)) throw Error('language detection failed');
    const m = mem();
    return {probabilities: Array.from({length: lidCount}, (_, i) => m.readFloatLE(out + 4 * i))};
  } finally { api.tinyasr_dealloc(p, b.length); api.tinyasr_dealloc(out, lidCount * 4); }
}
function audio(b) {
  if (lid) return detect(b);
  if (!job) throw Error('no open session');
  const p = put(b);
  try {
    if (job.live) return {events: JSON.parse(str(api.tinyasr_session_push(job.ptr, p, b.length / 4)))};
    api.tinyasr_file_push(job.ptr, p, b.length / 4);
    return {words: words()};
  } finally { api.tinyasr_dealloc(p, b.length); }
}

if (source !== 'stdin') load();
let parts = [], held = 0; // joined only when a whole frame is here: a pack arrives in hundreds of pieces
process.stdin.on('data', d => {
  parts.push(d);
  held += d.length;
  if (parts[0].length < 5) parts = [Buffer.concat(parts)];
  if (parts[0].length < 5 || held < 5 + parts[0].readUInt32LE(0)) return;
  let pending = Buffer.concat(parts);
  while (pending.length >= 5 && pending.length >= 5 + pending.readUInt32LE(0)) {
    const n = pending.readUInt32LE(0), kind = pending[4], body = pending.subarray(5, 5 + n);
    pending = pending.subarray(5 + n);
    if (!model && !lid) { load(body); continue; }
    try { send(kind === 65 ? audio(body) : command(JSON.parse(body.toString('utf8')))); }
    catch (e) {
      send({error: String(e.message || e)});
      if (e instanceof WebAssembly.RuntimeError) process.exit(1); // a trap leaves the instance unusable
    }
  }
  parts = pending.length ? [pending] : [];
  held = pending.length;
});
process.stdin.on('end', () => process.exit(0));
