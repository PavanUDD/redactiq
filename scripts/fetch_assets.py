"""Download public assets explicitly; inference never accesses the network."""
from pathlib import Path
from urllib.request import urlretrieve
ROOT=Path(__file__).resolve().parents[1]
ASSETS={
 'models/yunet.onnx':'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx',
 'models/LICENSE-YUNET':'https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/LICENSE',
 'assets/astronaut.png':'https://raw.githubusercontent.com/scikit-image/scikit-image/v0.22.0/skimage/data/astronaut.png'}
if __name__=='__main__':
 for file,url in ASSETS.items():
  path=ROOT/file; path.parent.mkdir(parents=True,exist_ok=True)
  if not path.exists(): urlretrieve(url,path)
  print(file,path.stat().st_size)
