import os
import cv2
import pickle
import shutil
import sys
s=64
with open('model.pkl','rb') as f:m=pickle.load(f)
def c(p):
 im=cv2.imread(p)
 if im is None:return None
 im=cv2.resize(im,(s,s)).flatten().astype('float32')
 return m.predict([im])[0]
src='to_classify'
out='sorted'
os.makedirs(out,exist_ok=True)
if len(sys.argv)>1:
 p=sys.argv[1]
 lab=c(p)
 if lab:
  d=os.path.join(out,lab);os.makedirs(d,exist_ok=True)
  shutil.move(p,os.path.join(d,os.path.basename(p)))
else:
 if os.path.isdir(src):
  for i in os.listdir(src):
   ip=os.path.join(src,i)
   if not os.path.isfile(ip):continue
   lab=c(ip)
   if not lab:continue
   d=os.path.join(out,lab);os.makedirs(d,exist_ok=True)
   try:shutil.move(ip,os.path.join(d,i))
   except:pass