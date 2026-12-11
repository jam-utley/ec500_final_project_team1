Running FoundationStereo:

Navigate to large_models/FoundationStereo/
Run "conda env create -f environment.yml"
Run "conda run -n foundation_stereo pip install flash-attn"
Run "conda activate foundation_stereo"
Download model weights from NVlabs here https://drive.google.com/drive/folders/1VhPebc_mMxWKccrv7pdQLTvXYVcLYpsf?usp=sharing and place in ./pretrained_models/
Change DATASET_PATH in middlebury_data_loop.py
Change MODEL in middlebury_data_loop.py
Run "python scripts/middlebury_data_loop.py"
View outputs in dataset folder in respective image folders
