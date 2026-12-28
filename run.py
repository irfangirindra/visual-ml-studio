import os
import sys
import threading
import time
import webbrowser
import uvicorn


def open_when_ready(server, port):
    while not server.started:
        time.sleep(.1)
    webbrowser.open(f'http://127.0.0.1:{port}/')


if __name__ == '__main__':
    port=int(os.environ.get('VML_PORT','8765'))
    server=uvicorn.Server(uvicorn.Config('app:app',host='127.0.0.1',port=port))
    if '--open' in sys.argv:
        threading.Thread(target=open_when_ready,args=(server,port),daemon=True).start()
    server.run()
