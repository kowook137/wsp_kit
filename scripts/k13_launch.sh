#!/bin/bash
# BRIEF §13: launch one image-policy repair job (agent driver + remote operator emulator). usage: k13_launch.sh <job>
cd /home/wook/Airlab/weight_as_policy/wsp_kit
job=$1; export PYTHONPATH=. WSP_HIDE=/home/wook/Airlab/idea_arxiv
nohup .venv/bin/python -m testbed.pih_img.operator serve --job runs/jobs/$job --watch --auto_approve > runs/jobs/$job/operator.log 2>&1 &
nohup .venv/bin/python -m wsp_kit.runner.driver $job --usd ${USD:-20} --hours 8 --model opus > runs/jobs/$job/driver.out 2>&1 &
echo launched $job
