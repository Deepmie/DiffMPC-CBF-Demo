import glob,json,sys
for prefix in sys.argv[1:]:
 for f in sorted(glob.glob(prefix+'*.jsonl')):
  with open(f,'rb') as stream:
   stream.seek(-50000,2)
   r=json.loads(stream.readlines()[-1])
  print(f[:-6],r['k'],round(r['progress'],4),round(r['plan'][0][5],3),r['status'],'crash' if r['crash'] else 'out' if r['out'] else 'success' if r['success'] else '-')
