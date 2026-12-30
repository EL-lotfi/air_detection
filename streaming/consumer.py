import json
import psycopg2
from kafka import KafkaConsumer, KafkaProducer

consumer = KafkaConsumer("raw_data", bootstrap_servers="localhost:9092", group_id="etl",
                         auto_offset_reset="earliest", enable_auto_commit=False)
producer = KafkaProducer(bootstrap_servers="localhost:9092", value_serializer=lambda x: json.dumps(x).encode())
db = psycopg2.connect(host="localhost", dbname="air", user="postgres", password="dev")

for msg in consumer:
    try:
        d = json.loads(msg.value)
        pm = float(d["pm2_5"])
        if not 0 <= pm <= 1000:
            raise ValueError("hors limites")
        sensor, ts = d["sensor_id"], d["timestamp"]
    except (ValueError, KeyError, TypeError) as e:
        print("rejeté :", e)
        consumer.commit()
        continue

    d["is_anomaly"] = pm > 100
    with db, db.cursor() as cur:
        cur.execute(
                "INSERT INTO measurements VALUES (%s,%s,%s,%s,%s) "
                "ON CONFLICT DO NOTHING",
                (sensor, ts, pm, d["is_anomaly"], d.get("injected_anomaly"))
                )
    producer.send("processed_data", d)
    if d["is_anomaly"]:
        producer.send("anomalies", d)
    producer.flush()
    consumer.commit()
    print(sensor, round(pm, 1), "ANOMALIE" if d["is_anomaly"] else "ok")
