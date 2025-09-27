high-level goal: 
- explore SSL methods, eg. contrastive learning, reconstruction, EMA-teacher, ...
- investigate how to get well-behaved latent spaces


## task list
### initial setup
1.0 write a zero-shot for the following setup:
- write a training script which uses contrastive learning on a very small MLP projecting the images onto a 2d latent space. the contrastive learning should push embeddings of augments from the same image together, and from different images apart. 
- we train on the mnist data set. do a train/test split. generate some augmentation functions. add a plotting function for showing examples before and after augmentation.
- as part of the training script, I want several plotting functions which track the progress of training every X epochs:
    - training loss (if useful)
    - knn label classification on validation set
    - the distribution of images across latent space, e.g. a subset of the val set across embedding space. maybe show the miniature images directly for good validation.
    - anything other you feel might be helpful at this stage
