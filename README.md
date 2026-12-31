# Why detectors miss small objects, and how slicing helps

The same detector (YOLOX-s) on the same drone photo: **16 vehicle detections** when the whole photo is processed at once, **173** when it is cut into overlapping tiles.

![Whole photo compared with tiles](comparison.jpg)

## Why it happens

The photo is 4000 px wide, but the model input is 640 px. After resizing, a car 40 px wide is only about 6 px wide.

## The method

1. Cut the image into overlapping 640 px tiles.
2. Run the detector on each tile and on the full image.
3. Drop boxes cut by an inner tile edge.
4. Merge all boxes with non-maximum suppression.

![How slicing works](how_it_works.jpg)

## Result

| Method | Vehicle detections | Model runs | Time (my computer, CPU) |
|---|---|---|---|
| Whole photo at once | 16 | 1 | 0.07 s |
| Tiles + full photo | 173 | 41 | 2.2 s |

![All detections with slicing](result_sliced.jpg)

**Limits:** the counts are detections, not verified vehicles. A few are false (for example, rooftop units). No ground truth was labelled, so this is not an accuracy measurement. It is one photo and one model.

## Run it

1. `pip install -r requirements.txt`
2. Make a `downloads` folder and put these two files in it:
   - [yolox_s.onnx](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx) (YOLOX, Apache 2.0)
   - [Sun_Ray_Shopping_Center.jpg](https://commons.wikimedia.org/wiki/File:Sun_Ray_Shopping_Center.jpg)
3. `python slice_test.py`

It writes `result_full.jpg` and `result_sliced.jpg`.

## Credits

- Photo: Eóin, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Sun_Ray_Shopping_Center.jpg), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cropped, resized and detection boxes added.
- Idea: Akyon et al., [Slicing Aided Hyper Inference](https://arxiv.org/abs/2202.06934) (ICIP 2022). This is a minimal version of the idea, not the SAHI library.
