import json, random, time
from datetime import datetime, timezone
from kafka import KafkaProducer

p = KafkaProducer(bootstrap_servers="localhost:9092" ,
                  value_serializer=lambda v: json.dumps(v).encode())

while True:
    anomaly = random.random() < 0.02
    p.send("raw_data", {
        "sensor_id": f"CAP_{random.randint(1, 5):03}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pm2_5": random.uniform(150, 300) if anomaly else random.uniform(5, 35),
        "injected_anomaly": anomaly,
    })
    time.sleep(1)
