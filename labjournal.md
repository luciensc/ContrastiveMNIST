vague goal: use some SSL methods to obtain latent 2d representations of MNIST that are clustered reasonably well by label, without using the labels.



### first experiments with contrastive loss (infoNCE) on ~ 5k mnist training images
on 5k training data, with current setup we reach ~ 50% val acc with kNN5 after ~ 70E

### add recon loss, constraint on latent space, changes to eval method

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

let's try a few other augments:
- even more resizing: qualitatively similar - run_20250928_145546_50E_even_more_resize
- no resizing, instead color jitter, rotation, perspective, blur - **run_20250928_150558_50E_other_augments**
--> and we recover the original behaviour where knn acc improves from ~ 25 to ~ 41%!!??
--> perform ablation to minimal functional set of augmentation(s)
new hypothesis: 'affine transformations' is the core function for invariance wrt position and angle. different sizes etc are kinda irrelevant bc all MNIST digits are similarly sized - angle and maybe position are much more significant

- affine only run: **run_20250928_151725_50E_affine_transf**: nope, also stagnant performance...????

- colorjitter, perspective, blur: 
hypothesis: perspective still introduces a lot of variation eg in size. but at this point I have no idea what really might be driving behaviour. in hindsight though, not only is MNIST +- size normalised, but also +- centered. so I see why at least the x,y shifting of the affine transformations wasn't too useful.

looking back, maybe the "less resize" run wasn't actually that bad - after the first epoch, it had already reached > 40%. other augmentations didn't do that.
so maybe less is more.

I need to look at the variation amongst the original pictures and try to replicate augments that simulate that.

observation after run: hovering around 40% @50E since the start.**run_20250928_152556_50E_3transforms**
-> clearly, together the three transforms are at least useful, and very quickly so. though they don't allow pushing beyond 40%.


### next step: observing 'natural' variation among MNIST: 
- line thickness is an important degree of variation
- lines touching vs not
- smooth borders vs not
- size varies slightly
- angle varies strongly
- digits are always well-centered - x,y, invariance is useless


### next experiment, trying to emulate natural variation:
- tweaked colorjitter (brightness and contrast)  - variation should cover line thickness, line border smoothness
- re-added affine transformations, but removed translations and reduced rotation and shearing effect size
- rare weak gaussian blur to affect overall smoothness
- kept random erasing, but limited to very small blocks - mimic idiosyncracy eg wrt lines touching etc
- changed order of transformations to not get weird artefacts like before

results: much better behaved latent space. ~49% k20 after 50E, and k1=40%
v promising!!
**run_20250928_161218_50E_manual_transform_optim**


now, the next goal is to:

### try to improve global coherence
should be visible by higher k20 knn, and also be clear from visual assessment of latent space

ideas: 
- temperature?
- regularisation: don't start at L2 > 1, just use L2 reg
- (noise in latent space? might be equivalent to L2)
- batch size

experiment: increase batch size from 256 to 512 **run_20250928_163340_batchsz_incr**
idea: see more examples at a time -> better global view?
by knn metric, slightly worse at 46% k20.


experiment: decrease temperature to .2 **run_20250928_170331_temp02**
-> peak knn20 @ 50%

experiment: add L2 regularisation starting at 0, without grace period up to 1
expectation: should cluster the space more tightly together

---



idea: compare val accuracies with various types of augmentation
-> get a feeling for effective levers

temp annealing?

add noise to latent space -> enfore more well-behaved structure?
gram matrix??

future: also try small transformer???