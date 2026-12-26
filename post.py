from kafka import KafkaProducer
import json
producer = KafkaProducer(bootstrap_servers="localhost:9092",
                         value_serializer=lambda v: json.dumps(v).encode())
for n in range(100):
    producer.send("anomalies", n)
