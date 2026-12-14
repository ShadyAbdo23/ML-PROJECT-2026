# Test Examples for the GUI

Ready-made inputs for the live demo of `gui/main.py`, with the result each saved model gives.
All results were produced with the saved models in this repository (no retraining).

Start the GUI from the project root:

```bat
python gui/main.py
```

## 1. Insurance Prediction tab

| # | Age | Sex | BMI | Children | Smoker | Region | Linear Regression | KNN Regressor | What it shows |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 45 | male | 28.5 | 2 | no | northwest | $9,891.95 | $9,216.97 | typical non-smoker: both models agree |
| 2 | 60 | female | 25.0 | 0 | no | northeast | $12,125.42 | $12,495.70 | age raises the cost |
| 3 | 30 | male | 28.5 | 1 | **yes** | northeast | $29,735.72 | $19,531.60 | same person as a smoker: cost jumps |
| 4 | 50 | male | 35.0 | 1 | **yes** | southeast | $36,086.30 | $37,523.46 | smoker + high BMI: the most expensive group |
| 5 | 19 | female | 22.0 | 0 | no | southwest | **−$717.48** | $4,359.90 | known limitation: Linear Regression can go below zero for young, low-BMI non-smokers; KNN cannot (it averages real charges) |

**Input validation (the GUI shows an error message instead of crashing):**

| Input | Message |
|---|---|
| Age = −5 | age must be between 18 and 100 |
| BMI = 0 | bmi must be between 10.0 and 70.0 |
| Age = 70 | prediction is shown with a warning: outside the training range (18–64), so it is an extrapolation |

## 2. Flower Classification tab

Images in [`flowers/`](flowers/). They are **not** from the Kaggle training dataset (see the credits below),
so they are new images the models have never seen.

| Image | True class | Logistic Regression (confidence) | KNN | K-Means (cluster) |
|---|---|---|---|---|
| `daisy_1.jpg` | daisy | daisy (81%) | daisy | daisy (1) |
| `daisy_2.jpg` | daisy | daisy (68%) | daisy | daisy (1) |
| `dandelion_1.jpg` | dandelion | dandelion (90%) | dandelion | dandelion (2) |
| `dandelion_2.jpg` | dandelion | dandelion (85%) | dandelion | sunflower (3) |
| `rose_1.jpg` | rose | rose (87%) | rose | dandelion (2) |
| `rose_2.jpg` | rose | rose (85%) | rose | dandelion (2) |
| `sunflower_1.jpg` | sunflower | sunflower (85%) | sunflower | sunflower (3) |
| `sunflower_2.jpg` | sunflower | sunflower (81%) | sunflower | daisy (1) |
| `tulip_1.jpg` | tulip | tulip (87%) | tulip | tulip (0) |
| `tulip_2.jpg` | tulip | tulip (85%) | tulip | dandelion (4) |
| `hard_daisy.jpg` | daisy | **rose (65%)** | daisy | dandelion (2) |

**How the examples were chosen:** 60 photos per class were run through the models
(Logistic Regression was right on 183 of 300, about 61%). For each class we kept two photos that Logistic Regression
and KNN both classify correctly, plus one photo the default model gets wrong.

**`hard_daisy.jpg` is a mistake on purpose**, to discuss in the defense: the daisy is photographed from below against a
plain blue sky. HOG + color-histogram features see large white petals on an unusual background, and Logistic Regression
answers *rose*, while KNN (closest training images) still finds *daisy*.

**K-Means is often wrong** even on these easy images. It is unsupervised: it groups images by feature similarity, not
by flower type, and a cluster is only named after the most frequent training label inside it. No cluster is mapped to
*rose*, so K-Means can never answer *rose*.

**Error case:** uploading a file that is not an image (for example a `.txt` renamed to `.jpg`) shows an error message.

## 3. SMS Spam Detection tab

| # | Message | Prediction |
|---|---|---|
| 1 | Congratulations! You have WON a GBP 1000 cash prize. Call 09061701461 now to claim. T&C apply | **SPAM** |
| 2 | FREE entry in our weekly competition! Text WIN to 87121 to receive your free ringtone | **SPAM** |
| 3 | URGENT! Your mobile number has been selected for a prize reward. Claim now by replying YES | **SPAM** |
| 4 | Hey, are we still meeting for lunch tomorrow at 1? | HAM |
| 5 | Ok I'll call you when I get home, mum says hi | HAM |
| 6 | Sorry I can't talk right now, I'm in a meeting. Will text you later | HAM |
| 7 | Call me now | HAM (only 1 word of the cleaned text is in the TF-IDF vocabulary: very little evidence) |

**Error case:** an empty message shows *"The message is empty. Please type an SMS message."*

## Image credits

The flower photos come from the TensorFlow `flower_photos` archive
(<https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz>), licensed CC-BY:

| File | Author | Source |
|---|---|---|
| `daisy_1.jpg` | Swallowtail Garden Seeds | https://www.flickr.com/photos/swallowtailgardenseeds/16482676953/ |
| `daisy_2.jpg` | Upupa4me | https://www.flickr.com/photos/meanderingwa/8645839873/ |
| `dandelion_1.jpg` | Nick Bramhall | https://www.flickr.com/photos/black_friction/148180650/ |
| `dandelion_2.jpg` | t-mizo | https://www.flickr.com/photos/tmizo/8647874151/ |
| `hard_daisy.jpg` | Audrey | https://www.flickr.com/photos/audreyjm529/294451721/ |
| `rose_1.jpg` | spisharam | https://www.flickr.com/photos/spisharam/2258973326/ |
| `rose_2.jpg` | ellhoisa | https://www.flickr.com/photos/51456203@N00/1540738662/ |
| `sunflower_1.jpg` | Phyllis Buchanan | https://www.flickr.com/photos/pgautier/200557979/ |
| `sunflower_2.jpg` | Florian Straub | https://www.flickr.com/photos/flominator/151898652/ |
| `tulip_1.jpg` | DncnH | https://www.flickr.com/photos/duncanh1/4312181724/ |
| `tulip_2.jpg` | Dan Kamminga | https://www.flickr.com/photos/dankamminga/11746276/ |
