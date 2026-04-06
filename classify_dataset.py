import argparse
import os
import shutil
import sys
def move_by_filename(src_dir,targets=('cat','dog','wild')):
 counts={k:0 for k in targets}
 for fname in os.listdir(src_dir):
  fpath=os.path.join(src_dir,fname)
  if not os.path.isfile(fpath):continue
  lower=fname.lower();placed=False
  for t in targets:
   if t in lower:
    dest_dir=os.path.join(src_dir,t);os.makedirs(dest_dir,exist_ok=True)
    shutil.move(fpath,os.path.join(dest_dir,fname));counts[t]+=1;placed=True;break
  if not placed:
   dest_dir=os.path.join(src_dir,'wild');os.makedirs(dest_dir,exist_ok=True)
   shutil.move(fpath,os.path.join(dest_dir,fname));counts['wild']+=1
 return counts
def move_by_model(src_dir,model_path,targets=('cat','dog','wild')):
 try:
  import cv2,pickle
 except Exception as e:
  print('Missing dependencies for model-based classification:',e);return{}
 with open(model_path,'rb') as f:model=pickle.load(f)
 s=64;counts={k:0 for k in targets}
 for fname in os.listdir(src_dir):
  fpath=os.path.join(src_dir,fname)
  if not os.path.isfile(fpath):continue
  im=cv2.imread(fpath)
  if im is None:continue
  im=cv2.resize(im,(s,s)).flatten().astype('float32')
  try:lab=model.predict([im])[0]
  except:lab=''
  lab=str(lab).lower()
  if 'cat' in lab:target='cat'
  elif 'dog' in lab:target='dog'
  else:target='wild'
  dest_dir=os.path.join(src_dir,target);os.makedirs(dest_dir,exist_ok=True)
  shutil.move(fpath,os.path.join(dest_dir,fname));counts[target]+=1
 return counts
def main():
 p=argparse.ArgumentParser(description='Classify images in a dataset folder into cat/dog/wild')
 p.add_argument('dataset',nargs='?',default='dataset',help='Path to dataset folder')
 p.add_argument('--model','-m',help='Path to model.pkl to use model predictions (optional)')
 args=p.parse_args();src=args.dataset
 if not os.path.isdir(src):print('Dataset folder not found:',src);sys.exit(1)
 if args.model:
  if not os.path.isfile(args.model):print('Model file not found:',args.model);sys.exit(1)
  counts=move_by_model(src,args.model)
 else:counts=move_by_filename(src)
 total=sum(counts.values())
 if total==0:
  print('No new files to classify in',src);print('\nExisting classified files:')
  for t in ('cat','dog','wild'):
   d=os.path.join(src,t);n=len([f for f in os.listdir(d) if os.path.isfile(os.path.join(d,f))]) if os.path.isdir(d) else 0
   print(f'  {t}: {n}')
 else:
  print('Classified Categories:')
  for k,v in counts.items():print(f'  {k}: {v}')
if __name__=='__main__':main()
