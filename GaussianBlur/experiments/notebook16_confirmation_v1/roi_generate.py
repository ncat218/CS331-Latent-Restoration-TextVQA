"""Ground a locked confirmation cohort with the NB16 frozen-Qwen ROI rule."""
import hashlib,json,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path('/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/notebook16_confirmation_v1')
NB16=ROOT.parent/'notebook16_enhancer_lora_ablation'
sys.path.insert(0,str(NB16))
from common16 import MODEL_PATH,IMAGES,config
from src.config import get_config
from src import roi_gen as RG
from src.roi import expand_bbox,validate_bbox
from PIL import Image

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 cohort=json.loads((ROOT/'cohort_manifest.json').read_text())['entries']
 cfg=get_config();cfg.paths.input_root=str(NB16/'input');cfg.paths.work_root=str(ROOT/'work')
 assert cfg.blur_radius==2. and cfg.roi_expand_ratio==.2
 (ROOT/'work').mkdir(exist_ok=True)
 questions=[SimpleNamespace(question_id=z['question_id'],question=z['question'],image_path=str(IMAGES/(z['image_id']+'.jpg'))) for z in cohort]
 model=RG.load_qwen_grounder(cfg,model_id=str(MODEL_PATH),max_pixels=1024*28*28,vision_dtype='fp32',lm_dtype='fp16')
 result=RG.generate_rois(questions,model,cfg,roi_path=str(ROOT/'work/roi_raw.json'),
  failures_path=str(ROOT/'work/roi_failures.json'),save_every=25,retry_failed=True)
 for attempt in range(2):
  retry_ids={int(k) for k,v in result['failures'].items() if RG.classify_failure(v)==RG.KIND_EXCEPTION}
  if not retry_ids:break
  print('ROI_EXCEPTION_RETRY',attempt+1,len(retry_ids),flush=True)
  retry_questions=[q for q in questions if q.question_id in retry_ids]
  result=RG.generate_rois(retry_questions,model,cfg,roi_path=str(ROOT/'work/roi_raw.json'),
   failures_path=str(ROOT/'work/roi_failures.json'),save_every=25,retry_failed=True)
 ids=[z['question_id'] for z in cohort]
 sizes={z['question_id']:(z['image_width'],z['image_height']) for z in cohort}
 lookup=RG.build_final_roi_lookup(ids,result['artifact'],result['failures'],lambda q:sizes[q],require_pipeline_tag=True)
 assert not lookup['pending'],lookup['pending']
 entries=[]
 for z in cohort:
  q=z['question_id'];r=lookup['lookup'][q];wh=sizes[q]
  assert validate_bbox(r['bbox'],wh) is None
  expanded=expand_bbox(r['bbox'],wh,cfg.roi_expand_ratio)
  assert validate_bbox(expanded,wh) is None
  with Image.open(IMAGES/(z['image_id']+'.jpg')) as im:assert im.size==wh
  entries.append({**z,'blur_radius':2.0,'roi_bbox_original':r['bbox'],'roi_bbox_expanded':expanded,
   'roi_fallback':r.get('roi_fallback'),'roi_source':r['source']})
 assert len(entries)==len(cohort)
 source=NB16/'source/src/roi_gen.py'
 manifest={'entries':entries,'cohort_manifest_sha256':digest(ROOT/'cohort_manifest.json'),
  'grounding_model_path':str(MODEL_PATH),'grounding_prompt':RG.GROUNDING_PROMPT,
  'grounding_vision_dtype':'fp32','grounding_lm_dtype':'fp16','blur_radius':2.0,'expand_ratio':0.2,
  'roi_source_hash_sha256':digest(source),'roi_generation_code_sha256':digest(__file__),
  'roi_raw_sha256':digest(ROOT/'work/roi_raw.json'),'roi_failures_sha256':digest(ROOT/'work/roi_failures.json'),
  'n_real':lookup['n_real'],'n_full_image':lookup['n_full_image']}
 (ROOT/'roi_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
 print('ROI_COMPLETE',len(entries),lookup['n_real'],lookup['n_full_image'],flush=True)
 jobs_path=ROOT/'audit/evaluation_jobs.json'
 jobs=json.loads(jobs_path.read_text()) if jobs_path.exists() else {}
 for group in ('frozen','raw','enhanced'):
  if group in jobs:continue
  cmd=['/cm/local/apps/slurm/current/bin/sbatch','--parsable','--nice=1000','--export=ALL,GROUP='+group,str(ROOT/'confirm_eval.slurm')]
  r=subprocess.run(cmd,check=True,capture_output=True,text=True)
  job_id=r.stdout.strip().split(';')[0]
  assert job_id.isdigit(),r.stdout
  jobs[group]={'job_id':int(job_id),'command':cmd,'depends_on':None}
  tmp=jobs_path.with_suffix('.json.tmp');tmp.write_text(json.dumps(jobs,indent=2)+'\n');tmp.replace(jobs_path)
  print('CONFIRM_SUBMITTED',group,job_id,flush=True)

if __name__=='__main__':main()
