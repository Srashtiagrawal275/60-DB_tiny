from deploy import *
main()
for model in api.list_models(author=org):
    if any(s in model.id.lower() for s in ['stt','asr','model-2','model2','v5','speech-to-text','zipformer']):
        print(model.id,model.private,'card:',any(f.rfilename=='README.md' for f in api.model_info(model.id).siblings))
print('Org model listing complete')
