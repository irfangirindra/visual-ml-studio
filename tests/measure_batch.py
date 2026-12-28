"""Measure loopback HTTP latency and server RSS. Requires httpx and psutil."""
import os
import time
import threading
import httpx
import psutil
from business_data import subscriptions, workflow


def run():
    process = psutil.Process(int(os.environ['VML_PID']))
    url = 'http://127.0.0.1:' + os.getenv('VML_PORT', '8765')
    with httpx.Client(base_url=url, timeout=120, trust_env=False) as api:
        for extra, count, pad in [(0, 500, 0), (0, 10000, 0), (19, 10000, 300)]:
            training = subscriptions(extra=extra)
            upload = api.post('/api/upload', files={'file': ('plans.csv', training, 'text/csv')})
            cfg = workflow(upload.raise_for_status().json()['id'], extra)
            handle = api.post('/api/run', json=cfg).raise_for_status().headers['X-Prediction-Handle']
            text = subscriptions(count, scoring=True, shift=True, extra=extra, pad=pad)
            rss = lambda: process.memory_info().rss / 2**20
            samples = [rss()]
            done = threading.Event()

            def monitor():
                while not done.wait(.005):
                    samples.append(rss())

            thread = threading.Thread(target=monitor)
            thread.start()
            try:
                start = time.perf_counter()
                response = api.post('/api/predict', json=dict(workflow=cfg, handle=handle, csv=text))
                elapsed = time.perf_counter()-start
                samples.append(rss())
            finally:
                done.set()
                thread.join()
            print(count, len(text.encode()), response.status_code, f'{elapsed:.3f}s',
                  f'{max(samples):.1f} MiB peak, +{max(samples)-samples[0]:.1f} MiB')
            if response.is_success:
                assert len(response.json()['rows']) == count
            elif os.getenv('BASELINE') != '1':
                raise ValueError(response.text[:200])


if __name__ == '__main__':
    run()
