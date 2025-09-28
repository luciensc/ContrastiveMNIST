### first experiments with contrastive loss (infoNCE) on ~ 5k mnist training images
on 5k training data, with current setup we reach ~ 50% val acc with kNN5 after ~ 70E

### add recon loss, constraint on latent space

**outputs/run_20250927_180032**
contrastive only: even after 200E, max around 55% accuracy wk20, k1=47%
however, latent space looks pretty plausible.

compare with reconstructive loss only:
**outputs/run_20250927_190905**:
after 50E: k20=38%; contrastive had reached same milestone at ~ 30E or earlier!
after 100E: k20 peak is still < 40%, where contrastive had reached ~ 50% by then
latent space looks much less well structured (irregular density, not using full unit circle, less clear clusters)

**-> conclusion: latent space obtained by contrastive loss is better for label recovery**
speculation: reconstruction requires encoding a lot more info in latent space than would be necessary for class identitiy.
contrastive learning gets closer to the heart of what we care about with by having to learn positional invariance etc. as robustness to augmentations.


maybe if reconstructive loss didn't aim to reconstruct noisy image, but the original, this would work better, but seems unlikely - applying the loss in latent space enables optimising the objective that we care about in latent space, whereas reconstructing to pixel space doesn't teach anything about e.g. pos. invariance etc.
see also e.g. JEPR architecture: evaluating loss in latent space seems the way to go.

**run_20250928_103852_50E_reconstructive**, **run_20250928_105308_50E_contrastive**:

ran again reconstructive vs contrastive for 50E to generate csv loss files with new logging function
for easier comparison later

### disentangling effects of different augmentations
look for minimal configuration that still does something: 

keep random resized crop -> might teach invariance wrt scale and ~ position (though not orientation): **run_20250928_111740_50E_resize_only**
-> doesn't seem to work well at all. after 50E, peak ~ 30% knn20.
looking at the augmentations, the augments barely imply the invariances of interest - not aggressive enough.

new run: more aggressive resize transformation, still nothing else: **run_20250928_113029_50E_more_resize**:
peak k20 @ 25%

try a run with barely any augmentation (only resizing): **run_20250928_143754_50E_less_resize**
knn accuracy actually decreases with training! ? upon retrospective observation, same happens with the previous run "more_resize" - inital performance is better than after 50E
maybe random projection of extremely similar images is already not too bad? and training just start encoding other stuff that we don't care about as it pertains to the numbers?

let's try a few experiments with some other augmentations








---



idea: compare val accuracies with various types of augmentation
-> get a feeling for effective levers

temp annealing?

add noise to latent space -> enfore more well-behaved structure?
gram matrix??

future: also try small transformer???