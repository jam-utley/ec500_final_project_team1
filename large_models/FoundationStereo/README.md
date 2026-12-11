Running FoundationStereo:

1. Navigate to large_models/FoundationStereo/
2. Run "conda env create -f environment.yml"
3. Run "conda run -n foundation_stereo pip install flash-attn"
4. Run "conda activate foundation_stereo"
5. Download model weights from NVlabs here https://drive.google.com/drive/folders/1VhPebc_mMxWKccrv7pdQLTvXYVcLYpsf?usp=sharing and place in ./pretrained_models/
6. Change DATASET_PATH in middlebury_data_loop.py
7. Change MODEL in middlebury_data_loop.py
8. Run "python scripts/middlebury_data_loop.py"
9. View outputs in dataset folder in respective image folders
