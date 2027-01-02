# Generate token.json
docker exec -w /data/workspace-261231 cann-3000-pangu-1b python3 03-make-feed.py 
# Make feed.npz
docker exec -w /data/workspace-261231 cann-3000-pangu-1b python3 -u 03-make-feed.py
# Start BERT inference across envrionments, AIO
docker exec -w /data/workspace-261231 cann-3000-pangu-1b python3 -u 03-ask-question.py
