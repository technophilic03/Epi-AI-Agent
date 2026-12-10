from dataclasses import replace

def native_env(tmp_path):
    return {'REPORT_AGENT_AUTH_MODE': 'local',
        'REPORT_AGENT_RUNTIME_ROOT': str(tmp_path / 'runtime'),
        'REPORT_AGENT_STUDY_ROOT': str(tmp_path / 'studies'),
        'REPORT_AGENT_CONVERSATION_COST_ENABLED': '1',
        'BEDROCK_API_KEY': 'unit-test-key', 'BEDROCK_REGION': 'us-east-1',
        'OPENAI_API_KEY': 'unit-test-key'}

def mixed_catalog():
    from utils.model_availability import ModelAvailability
    from utils.model_runtime_profiles import MODEL_RUNTIME_PROFILES
    native = MODEL_RUNTIME_PROFILES['gpt-5.6-terra']
    bedrock = replace(native, model_id='bedrock:openai.gpt-5.6-terra', provider='bedrock',
        api_key_env='BEDROCK_API_KEY', bedrock_region='us-east-1',
        remote_model_id='us.openai.gpt-5.6-terra')
    return ModelAvailability({bedrock.model_id: bedrock}, (bedrock.model_id,), bedrock.model_id, bedrock.model_id)
