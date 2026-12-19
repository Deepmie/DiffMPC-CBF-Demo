import glob,json,os
for p in ['pert','w__','m__','a__','u__','replay4']:
 fs=glob.glob(p+'*.jsonl')
 if not fs:continue
 ongoing=[];ended=[]
 for f in fs:
  with open(f,'rb') as stream:
   stream.seek(max(0,os.stat(f).st_size-75000))
   r=json.loads(stream.readlines()[-1])
   if r['out'] or r['success'] or r['crash']:ended.append(f[0:-6]+' '+('out' if r['out'] else 'ok' if r['success'] else 'X')+str(r['k']+1))
   else:ongoing.append(r['k'])
 print(p,len(ongoing),max(ongoing,default=0),*sorted(ended))
