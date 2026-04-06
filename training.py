import os,cv2,numpy as np,pickle,sys
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
p="dataset";s=64;d=[];l=[]
if not os.path.isdir(p):
 os.makedirs(p,exist_ok=True)
for c in os.listdir(p):
 cp=os.path.join(p,c)
 if not os.path.isdir(cp):continue
 for i in os.listdir(cp):
  ip=os.path.join(cp,i)
  if not os.path.isfile(ip):continue
  try:
   im=cv2.imread(ip);im=cv2.resize(im,(s,s));im=im.flatten();d.append(im);l.append(c)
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