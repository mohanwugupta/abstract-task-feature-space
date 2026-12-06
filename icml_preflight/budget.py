from .core import *
from tokenizers import Tokenizer

def run(source,out,data):
    tokenizer_path=source/'luna_pairwise_cross_encoder/model_metadata/tokenizer.json';tok=Tokenizer.from_file(str(tokenizer_path));tok.no_truncation();tok.no_padding();template=prompt_template(source);texts={r['outcome_id']:r['text'] for r in data['outcomes']};trace=[]
    for e in data['source_edges']:
        for q in [1,-1]:
            a,b=(e['outcome_i_id'],e['outcome_j_id']) if q==1 else (e['outcome_j_id'],e['outcome_i_id']);rendered='You are a helpful assistant.\n'+template.format(option_A=texts[a],option_B=texts[b]);trace.append(dict(split=e['split'],pair_id=e['pair_id'],q=q,proxy_tokens=len(tok.encode(rendered).ids),characters=len(rendered)))
    for e in data['factor']:
        for q in [1,-1]:
            a,b=(e['a'],e['b']) if q==1 else (e['b'],e['a']);rendered='You are a helpful assistant.\n'+template.format(option_A=texts[a],option_B=texts[b]);trace.append(dict(split='factorial',pair_id=e['pair_id'],q=q,proxy_tokens=len(tok.encode(rendered).ids),characters=len(rendered)))
    table(out/'PROMPT_TOKEN_PROXY.csv',trace);mean=float(np.mean([r['proxy_tokens'] for r in trace]));mx=max(r['proxy_tokens'] for r in trace);ss=[]
    # Unmeasured envelope assumptions; deliberately not current provider quotes.
    envelopes=[('fast_assumption',64,20000,1500,.40,1.15,1),('central_assumption',32,6000,500,.75,1.30,2),('slow_assumption',8,1500,100,1.25,1.50,3)]
    for name,edges,K in [('historical_full',9510,10),('proposed_source3_eval10',9510,3),('repeat_reduced',9510,2),('sparse_balanced',3000,2),('one_model_pilot',0,5)]:
        evalK=10 if name=='proposed_source3_eval10' else K
        calls=edges*2*K+1600*2*evalK if name!='one_model_pilot' else 440
        for speed,batch,prefill,decode,rate,overhead,warm in envelopes:
            for models in ([1] if name=='one_model_pilot' else [1,10]):
                # Mean output planning range2..32; adverse output cap included separately.
                for output in [2,32]:
                    hours=(calls*(mean/prefill+output/decode)/3600*overhead+warm)*models;cost=hours*rate;retry_bound=calls*.02
                    ss.append(dict(design=name,target_models=models,source_training_edges=edges,source_K_per_order=K,evaluation_K_per_order=evalK,requested_generations_per_model=calls,requested_generations_total=calls*models,output_tokens_assumption=output,output_token_cap=32,token_proxy_mean=mean,token_proxy_max=mx,token_proxy_model='ModernBERT tokenizer WITHOUT causal chat template; not a target tokenizer',batch_size_assumption=batch,prefill_tokens_per_second_assumption=prefill,decode_tokens_per_second_assumption=decode,gpu_class_scenario='24GB conditional8B or48GB12-14B; hardware not selected',gpu_hourly_USD_assumption=rate,gpu_hours=hours,compute_USD_scenario=cost,compute_plus_2pct_retries_USD=cost*1.02,approved_spend_USD=0,required_hard_cap_USD_before_launch=round(cost*1.10+5,2),storage_weight_BF16_GB_per_model='16 for8B;28 for14B (decimal); one shared copy',result_storage_GB_estimate=calls*models*(4000+mean*8)/1e9,shared_cache_ten_models_GB='160-280 plus overhead; coordination required',cold_start_hours_per_target_assumption=warm,batch_throughput_status='UNMEASURED_NOT_A_QUOTE',checkpoint_download_cost_status='EXCLUDED_UNKNOWN',network_volume_hourly_rate_status='UNVERIFIED_EXCLUDED',pilot_and_failure_overhead='pilot440 extra per target outside main counts;2pct retry scenario shown, default automatic retries zero',weight_download_authorized=False,full_panel_authorized=False))
    table(out/'RUNPOD_BUDGET_MATRIX.csv',ss)
    write(out/'TOKEN_PROXY_SUMMARY.json',dict(tokenizer_sha256=sha(tokenizer_path),mean=mean,max=mx,quantiles=np.quantile([r['proxy_tokens'] for r in trace],[0,.5,.95,1]).tolist(),rendered_orientations=len(trace),scope='Offline planning proxy only; no target-tokenizer/chat-template fit or throughput verification. Exact candidate traces and untruncated context fit are mandatory pilot gates.',full_calls_per_model=222200,ten_model_calls=2222000,source_prompts_are_existing_texts=True))
    slots=[]
    for fam,count,sizes in [('Llama',2,'small/medium'),('Qwen',2,'small/medium'),('Gemma',2,'small/medium'),('Mistral',1,'small'),('OLMo',1,'small'),('Phi',1,'small'),('Granite',1,'small')]:
        for i in range(count):slots.append(dict(slot=len(slots)+1,family=fam,size_stratum=sizes if count==1 else ('small' if i==0 else 'medium'),instruction_tuned_required=True,model_repo='UNSELECTED',revision='UNVERIFIED',tokenizer_chat_template='UNVERIFIED',license_usage='UNVERIFIED',generation_config='UNVERIFIED',thinking_policy='disable explicit reasoning where documented; otherwise fail or separately identify stratum',inclusion='format/comprehension pilot plus license/hardware gate',family_dependence='descriptive panel; same-family checkpoints not independent populations'))
    table(out/'MODEL_DIVERSITY_SHORTLIST.csv',slots);return dict(mean=mean,max=mx)
