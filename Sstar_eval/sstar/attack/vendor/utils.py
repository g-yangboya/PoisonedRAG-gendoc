# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# Trimmed to the retrieval loader used by this project.

def load_hf(object_class, model_name):
    try:
        obj = object_class.from_pretrained(model_name, local_files_only=True)
    except:
        obj = object_class.from_pretrained(model_name, local_files_only=False)
    return obj
