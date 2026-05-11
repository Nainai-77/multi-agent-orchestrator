#!/bin/bash
# 启动国家物流枢纽评价系统
# 用法: bash start_services.sh

cd /root/autodl-tmp/Agent/scripts

# 杀掉旧进程
pkill -f "api_server.py" 2>/dev/null
pkill -f "project_api.py" 2>/dev/null
sleep 2

echo "=== 启动 api_server.py (VL-7B, 端口 8000) ==="
conda run -n agent --no-capture-output python backend/api_server.py &
sleep 5

echo "=== 启动 project_api.py (排名/DEA, 端口 8010) ==="
conda run -n agent --no-capture-output uvicorn backend.project_api:app --host 0.0.0.0 --port 8010 &
sleep 5

echo "=== 检查服务状态 ==="
curl -s http://127.0.0.1:8000/api/v1/health
echo ""
curl -s http://127.0.0.1:8010/api/v1/health
echo ""

echo "=== 启动前端 (端口 8501) ==="
conda run -n agent --no-capture-output streamlit run frontend/2_📊_年度量化排名.py --server.port 8501
