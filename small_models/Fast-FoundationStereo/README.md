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
