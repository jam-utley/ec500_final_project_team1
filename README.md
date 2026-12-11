# ec500_final_project_team1

Orienteering in the Repo
---
Instructions are model specific. See the large_models for the three large models (s2m2, foundation stereo, and stereo anywhere) and see small_models for the two smaller models (fast foundation stereo, Lite Any Stereo v2). Also see FoundationStereo instructions below

For guides on how to run the three models in our project, including how to download the Middlebury 2021 Dataset and how to quantize Lite Any Stereo v2, see the downloading_and_quantization_instructions folder!

Otherwise you can see the three models in large_models and small_models directly as cloned from their respective github pages.

S2M2: https://github.com/junhong-3dv/s2m2

Stereo Anywhere: https://github.com/bartn8/stereoanywhere 

Foundation Stereo: https://github.com/NVlabs/FoundationStereo

Lite Any Stereo V2: https://tomtomtommi.github.io/LiteAnyStereoV2/

Fast Foundation Stereo: https://github.com/nvlabs/fast-foundationstereo

______

Dataset Download and Per Model Abbreviated Instructions
---
Middlebury Dataset Download Instructions for Foundation Stereo:
(No special packages required)
1. Run "python3 dataset_maker_v4.py"
2. "dataset" path will be created and the 2014 Middlebury Dataset will be downloaded, unzipped, and parsed\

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

Running Fast-FoundationStereo (Pytorch):
1. Navigate to large_models/Fast-FoundationStereo/
2. Run "conda create -n ffs python=3.12 && conda activate ffs"
3. Run "pip install torch==2.6.0 torchvision==0.21.0 xformers --index-url https://download.pytorch.org/whl/cu124"
4. Run "pip install -r requirements.txt"
5. Download model weights from here https://drive.google.com/drive/folders/1HuTt7UIp7gQsMiDvJwVuWmKpvFzIIMap and place in ./weights/
6. Change DATASET_PATH in middlebury_data_loop_v3.py
7. Change MODEL in middlebury_data_loop_v3.py
8. Run "python scripts/middlebury_data_loop_v3.py"
9. View outputs in dataset folder in respective image folders

Running Fast-FoundationStereo (ONNX)
1. Run steps 1-5 of Pytorch instructions
2. Download custom models including quantized from here https://drive.google.com/drive/folders/1sWQSpKKC5YsirL9EdbOMpNMfmulCqxMF?usp=sharing
3. Change DATASET_PATH in middlebury_data_loop_v3_onnx.py
4. Change MODEL in middlebury_data_loop_v3_onnx.py to desired
5. Change CONFIG_FILE in middlebury_data_loop_v3_onnx.py to matching .yml for model
6. Run "python scripts/middlebury_data_loop_v3_onnx.py"
7. View outputs in dataset folder in respective image folders
