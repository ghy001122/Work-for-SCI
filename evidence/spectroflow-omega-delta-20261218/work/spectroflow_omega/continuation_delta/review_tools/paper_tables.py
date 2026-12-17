"""Copy each printed panel verbatim, with a line-by-line index to its source numbers."""
from pathlib import Path
import re,csv,io
from collections import defaultdict
R=Path(__file__).resolve().parents[1];O=R.parent;D=O.parent/'spectroflow_delta'
def serialize(data):
 s=io.StringIO(newline='')
 csv.writer(s,lineterminator='\n').writerows(data)
 return s.getvalue().encode('utf-8-sig')
def make(out):
 info=[['study','table','panel','file','source_line','data_rows','caption']]
 links=[['study','file','data_row','manuscript_line','source_from_study','source_data_row','column','raw','format','printed']]
 files={}
 for study,p in [('Omega',O),('Delta',D)]:
  refs=defaultdict(list)
  with (p/('evidence/numbers.csv' if p==O else 'evidence/claims.csv')).open(encoding='utf-8-sig',newline='') as f:
   for row in csv.DictReader(f):
    if row['document']=='manuscript/main.md':refs[int(row['line'])].append(row)
  text=(p/'manuscript/main.md').read_text(encoding='utf8').splitlines()
  seen=set();n=0
  for i,line in enumerate(text):
   m=re.match(r'^\*\*Table (\d+)\.',line)
   if m:n=int(m[1]);cap=line.replace('**','');j=0
   if not (line.startswith('|') and not text[i-1].startswith('|')):continue
   seen.add(n);j+=1
   name=f'{study}_Table{n}{chr(64+j)}.csv'
   def parse(s):return [x.strip() for x in s.strip('|').split('|')]
   body=[parse(line)]
   assert all(set(x)<={'-',':'} for x in parse(text[i+1]))
   k=i+2
   while k<len(text) and text[k].startswith('|'):
    fields=parse(text[k]);assert len(fields)==len(body[0])
    body.append(fields)
    for item in refs[k+1]:
     assert item['printed'] in text[k]
     links.append([study,name,len(body)-1,k+1,item['source'],item['data_row'],item['column'],
      item.get('value',item.get('raw')),item['fmt'],item['printed']])
    k+=1
   info.append([study,n,j,name,i+1,len(body)-1,cap])
   files[name]=serialize(body)
  assert seen==set(range(1,6))
 files['panels.csv']=serialize(info);files['numbers.csv']=serialize(links)
 out.mkdir(parents=True,exist_ok=True)
 for name,b in files.items():
  path=out/name
  if not path.exists():path.write_bytes(b)
  assert path.read_bytes()==b,name
  if out!=R/'paper_tables':assert (R/'paper_tables'/name).read_bytes()==b,name
 return dict(tables=10,panels=len(info)-1,indexed_values=len(links)-1)
if __name__=='__main__':print(make(R/'paper_tables'))
