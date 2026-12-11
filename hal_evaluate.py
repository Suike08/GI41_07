import tensorflow as tf
import os, glob
import cv2

import numpy as np
import matplotlib.pyplot as plt
import random



# pythonの関数
def display(title, numbers, images):
  fig = plt.figure(figsize=(10,10))
  fig = fig.canvas.manager.set_window_title(title)

  for i in range(25):
    plt.subplot(5,5,i+1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    index = random.randrange(images.shape[0])
    plt.imshow(images[index])
    plt.xlabel(str(numbers[index]))
  plt.show()
# pythonの関数終わり


images = []
labels = []

#画像読み込み
files = glob.glob('hal_test/oh/*.jpg')
for i, file in enumerate(files):
  img = cv2.imread(file)
  img = cv2.resize(img,(64,64))
  data = np.asarray(img)
  images.append(data)
  labels.append(0)


#画像読み込み
files = glob.glob('hal_test/nh/*.jpg')
for i, file in enumerate(files):
  img = cv2.imread(file)
  img = cv2.resize(img,(64,64))
  data = np.asarray(img)
  images.append(data)
  labels.append(1)


#画像読み込み
files = glob.glob('hal_test/th/*.jpg')
for i, file in enumerate(files):
  img = cv2.imread(file)
  img = cv2.resize(img,(64,64))
  data = np.asarray(img)
  images.append(data)
  labels.append(2)


images = np.array(images)
labels = np.array(labels)

#正規化
images = images / 255.0

#表示
display('確認用',labels, images)


model = tf.keras.models.load_model('hal_model.keras', compile=False)

# モデルの評価関数は利用しない
#test_loss, test_acc = model.evaluate(images,  labels, verbose=2)
#print('\nTest accuracy:', test_acc)


# 3校の認識率の平均を算出
scores = model.predict(images, verbose=0)
pred = np.argmax(scores, axis=1)

class_accuracy = [
    np.mean(pred[labels == c] == c)
    for c in range(3)
]

ranking_score = np.mean(class_accuracy)

print("平均認識率", ranking_score)