import sys,pathlib,tempfile,contextlib,io
import pandas as pd
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import check
from prepare import ROOT,ALL
# Tiny synthetic fixtures exercise the manifest matcher without selecting real records by label.
with tempfile.TemporaryDirectory() as d:
    root=pathlib.Path(d)
    check.ROOT=root
    check.verify=lambda ds,a:dict()
    records=[]
    for ds in ALL:
        (root/ds).mkdir()
        z=pd.DataFrame([(s,ds,'X'+str(j),'2010-01-01','2010-01-02',1,1,1,False) for j,s in enumerate(['train','dev','test'])],columns=['split','dataset','ticker','T','D','y','news_count','covered_days','cross_boundary'])
        for name in ['paper_windows','stocknet_candidate']:z.to_parquet(root/ds/(name+'.parquet'))
        records.append(z)
    ref=pd.concat(records,ignore_index=True)
    check.targets[['paper_n','paper_up','paper_down']]=[1,1,0]
    for case in ['clean','wrong_key','wrong_label','duplicate','bad_date']:
        frame=ref.copy()
        if case=='wrong_key':frame.at[2,'ticker']='MISSING'
        if case=='wrong_label':frame.at[4,'y']=0
        if case=='duplicate':frame=pd.concat([frame,frame.iloc[:1]])
        if case=='bad_date':frame.at[5,'D']='2010-01-06'
        frame.to_csv(root/'keys.csv',index=False)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                result=check.audit(root/'keys.csv')
            assert result['verified_author_rows']==(case=='clean') and case!='duplicate'
            assert not result['training_allowed']
        except ValueError:
            assert case=='duplicate'
        print(case,'passed')
