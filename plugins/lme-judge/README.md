# ReMe LongMemEval Judge

Trusted LongMemEval scoring plugin. It uses the released `reme-ai[as]==0.4.2.3` runtime. Install it alongside `plugins/lme` for a full benchmark run. Meta-ReMe candidate bundles must not include this plugin.

Unrecognized yes/no output is retried once. If both outputs are invalid, the Job fails instead of returning a score.
