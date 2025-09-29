goal: few simple experiments to get a meaningful, smooth 2d latent representation of MNIST without using labels - SSL

methods
- augmentations
- contrastive loss and reconstructive loss
- eval knn with k1, k5, k20 acc

key findings:
- contrastive vs reconstructive loss

- augmentations should match within-label variance to enable representation to be invariant

- l2 regularisation helps forming a coherent space


examples:
latent space

training plot

