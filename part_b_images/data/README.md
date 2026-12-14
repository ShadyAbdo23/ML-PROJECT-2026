# Part B dataset: Flowers Recognition

The images are not uploaded to the repository because the dataset is large (about 240 MB, 4,317 images).

- **Dataset:** Flowers Recognition (Kaggle)
- **Download:** https://www.kaggle.com/datasets/alxmamaev/flowers-recognition
- **Classes (5):** daisy, dandelion, rose, sunflower, tulip

## Where to put the images

`preprocessing/flowers_data_prep.py` reads the images from a `flowers/` folder next to it.
After downloading, place the five class folders like this:

```
part_b_images/preprocessing/flowers/daisy/*.jpg
part_b_images/preprocessing/flowers/dandelion/*.jpg
part_b_images/preprocessing/flowers/rose/*.jpg
part_b_images/preprocessing/flowers/sunflower/*.jpg
part_b_images/preprocessing/flowers/tulip/*.jpg
```

Then run it from inside `part_b_images/preprocessing/`:

```
python flowers_data_prep.py
```

The output is saved in `part_b_images/preprocessing/artifacts/flowers/`, which is where `flowers_models.ipynb` reads it from.
The saved outputs are already in the repository, so the models notebook can be run without downloading the images.
