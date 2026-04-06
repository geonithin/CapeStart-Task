import os
import cv2
import numpy as np
import pickle
import sys
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
p="dataset";s=64;d=[];l=[]
if not os.path.isdir(p):os.makedirs(p,exist_ok=True)
for entry in os.listdir(p):
 path=os.path.join(p,entry)
 if os.path.isdir(path):
  label=entry
  for i in os.listdir(path):
   ip=os.path.join(path,i)
   if not os.path.isfile(ip):continue
   try:
    im=cv2.imread(ip);im=cv2.resize(im,(s,s));im=im.flatten();d.append(im);l.append(label)
   except:pass
 elif os.path.isfile(path):
  parts=entry.split('_')
  label=parts[1] if len(parts)>1 else 'unknown'
  try:
   im=cv2.imread(path);im=cv2.resize(im,(s,s));im=im.flatten();d.append(im);l.append(label)
  except:pass
d=np.array(d);l=np.array(l)
if d.size==0:
 print('no images found in dataset')
 sys.exit(1)
x1,x2,y1,y2=train_test_split(d,l,test_size=0.2,random_state=42)
m=KNeighborsClassifier(n_neighbors=3)
m.fit(x1,y1)
print('Accuracy:',m.score(x2,y2))
with open('model.pkl','wb') as f:pickle.dump(m,f)