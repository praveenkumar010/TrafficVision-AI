"""Train YOLOv8 helmet detector on documented held-out splits."""
import argparse, hashlib, json, pathlib, random, shutil, tempfile, urllib.request, zipfile
import yaml
SOURCE='https://huggingface.co/datasets/DeBoniz/helmet-detection-dataset/resolve/main/helmet-detection-dataset.zip'
SPLITS=('train','val','test')
def prepare(root,target,limits):
    rng=random.Random(42); seen=set(); counts={}; classes={}
    for split in ('test','val','train'):
        inp=root/split/'images'; lab=root/split/'labels'; dest=target/split
        (dest/'images').mkdir(parents=True,exist_ok=True); (dest/'labels').mkdir(parents=True,exist_ok=True)
        imgs=sorted(p for p in inp.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'}); rng.shuffle(imgs)
        n=0; cls=[0,0]
        for p in imgs:
            if limits[split] and n>=limits[split]: break
            l=lab/(p.stem+'.txt')
            if not l.is_file(): continue
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            if h in seen: continue
            local=[0,0]
            for line in l.read_text().splitlines():
                if not line.strip(): continue
                v=line.split(); assert len(v)==5 and v[0] in ('0','1'),(l,line)
                assert all(0<=float(x)<=1 for x in v[1:]),(l,line)
                local[int(v[0])]+=1
            seen.add(h); shutil.copyfile(p,dest/'images'/p.name); shutil.copyfile(l,dest/'labels'/l.name); n+=1
            cls=[x+y for x,y in zip(cls,local)]
        if n==0 or min(cls)==0: raise ValueError(f'{split} missing images or one class: {n}, {cls}')
        counts[split]=n; classes[split]=cls
    cfg={'path':str(target.resolve()),'train':'train/images','val':'val/images','test':'test/images','names':{0:'helmet',1:'no_helmet'}}
    y=target/'data.yaml'; y.write_text(yaml.safe_dump(cfg)); return y,counts,classes
def unpack(path,directory):
    with zipfile.ZipFile(path) as z:
        base=directory.resolve()
        for member in z.infolist():
            if not (base/member.filename).resolve().is_relative_to(base): raise ValueError('Unsafe archive')
        z.extractall(base)
    roots=[p.parent for p in directory.rglob('train') if p.is_dir() and all((p.parent/s/'images').is_dir() and (p.parent/s/'labels').is_dir() for s in SPLITS)]
    if len(roots)!=1: raise ValueError(f'Unexpected dataset roots: {roots}')
    return roots[0]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--dataset-dir'); ap.add_argument('--epochs',type=int,default=5); ap.add_argument('--train-limit',type=int,default=512); ap.add_argument('--val-limit',type=int,default=128); ap.add_argument('--test-limit',type=int,default=128); ap.add_argument('--imgsz',type=int,default=320); ap.add_argument('--device',default='cpu'); ap.add_argument('--batch',type=int,default=8); args=ap.parse_args()
    from ultralytics import YOLO
    import cv2
    out=pathlib.Path('training-results').resolve(); out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        tmp=pathlib.Path(temp)
        if args.dataset_dir: root=pathlib.Path(args.dataset_dir); provenance='User supplied directory'
        else:
            path=tmp/'dataset.zip'
            with urllib.request.urlopen(SOURCE,timeout=180) as response,path.open('wb') as f: shutil.copyfileobj(response,f,1024*1024)
            root=unpack(path,tmp/'extracted'); provenance=SOURCE
        cfg,counts,classes=prepare(root,tmp/'prepared',{'train':args.train_limit,'val':args.val_limit,'test':args.test_limit})
        model=YOLO('yolov8n.pt'); model.train(data=str(cfg),epochs=args.epochs,imgsz=args.imgsz,batch=args.batch,device=args.device,workers=0,seed=42,project=str(out),name='fit',exist_ok=True,plots=False,verbose=False)
        best=pathlib.Path(model.trainer.best); assert best.is_file(); shutil.copyfile(best,out/'helmet.pt')
        trained=YOLO(str(out/'helmet.pt')); metrics=trained.val(data=str(cfg),split='test',imgsz=args.imgsz,device=args.device,batch=args.batch,workers=0,project=str(out),name='heldout',plots=True,verbose=False)
        result={'dataset':provenance,'image_counts':counts,'box_counts_helmet_no_helmet':classes,'epochs':args.epochs,'imgsz':args.imgsz,'test_map50':float(metrics.box.map50),'test_map50_95':float(metrics.box.map),'test_precision':float(metrics.box.mp),'test_recall':float(metrics.box.mr),'warning':'Mixed industrial and road images; exact deduplication only, not independent camera/video split. CPU subset baseline.'}
        (out/'metrics.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
        sample=next((tmp/'prepared/test/images').iterdir()); img=cv2.imread(str(sample)); assert img is not None
        pred=trained.predict(img,verbose=False,imgsz=args.imgsz)[0]; assert cv2.imwrite(str(out/'heldout_prediction.jpg'),pred.plot())
if __name__=='__main__': main()
