"""Run a single live pilot with an isolated policy process and fresh memory."""
import os, signal, subprocess, sys, tempfile, time, re
from pathlib import Path
from cases import suite,task,seed
root=Path(__file__).resolve().parents[1]
check=sys.argv[1:]==['--check']
def command(run, endpoint):
    return [str(root/'stage10_final/assisted_cli.py'),'--robot','libero','--suite',suite,'--task',str(task),
            '--seed',__import__('os').environ['FORMAL_SEED'],'--libero-type','pro','--planner','api','--model','openai:gpt-5.4-mini',
            '--max-turns','30','--max-tokens','8192','--planner-timeout-s','600',
            '--max-episode-steps','1024','--am-endpoint',endpoint,
            '--memory-profile','local','--memory-dir',str(run/'memory'),
            '--output-dir',str(run/'episode'),'--record-trajectory']

if check:
    from rpent.cli.main import _build_argparser, get_robot_spec
    parser=_build_argparser()
    spec=get_robot_spec('libero')
    spec.add_cli_args(parser,use_dashboard=False)
    args=parser.parse_args(command(root,'socket://127.0.0.1:12345')[1:])
    print('Parsed',args.model,args.max_turns,args.suite)
    sys.exit()
if not os.getenv('OPENAI_API_KEY') or not os.getenv('SLURM_STEP_ID'):
    sys.exit('Requires key and Slurm step')
run=root/('live-'+os.environ['SLURM_JOB_ID'])
run.mkdir(mode=0o700)
(run/'config').mkdir()
(run/'memory').mkdir()
(run/'memory/MEMORY.md').write_text("# Assisted object pilot\nUse the SAM3-guided SmolVLA pick and returned carry steps.")
env=os.environ.copy()
env.pop('OPENAI_API_KEY',None)
log=run/'policy.log'
with log.open('x') as stream:
    proc=subprocess.Popen([sys.executable,root/'server.py'],env=env,stdout=stream,
                          stderr=subprocess.STDOUT,start_new_session=True)
    try:
        deadline=time.monotonic()+420
        while proc.poll() is None and time.monotonic()<deadline:
            match=re.search(r'RPC server listening on (socket://127\.0\.0\.1:\d+)',log.read_text())
            if match:
                subprocess.run([sys.executable,*command(run,match[1])],cwd=root.parent/'RPent',check=True)
                break
            time.sleep(1)
        else:
            sys.exit('Policy unavailable. See policy.log')
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            proc.wait(timeout=10)
