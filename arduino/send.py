"""Example: python send.py /dev/ttyACM0 samples.raw"""
import argparse
from pathlib import Path
import serial

parser=argparse.ArgumentParser(description='Send 28 by 28 grayscale frames to PixelDigits.')
parser.add_argument('port',help='Uno serial port, e.g. COM3 or /dev/ttyACM0')
parser.add_argument('frames',type=Path,help='one or more 784-byte frames')
args=parser.parse_args()
if not args.frames.stat().st_size or args.frames.stat().st_size%784:
    parser.error('Expected a nonempty file containing complete 784-byte frames.')

def receive(board):
    while True:
        line=board.readline().strip()
        if not line:
            raise TimeoutError('No reply. Check the port and press reset just after starting this script.')
        if line==b'READY':
            return
        print(line.decode('ascii',errors='replace'))

with serial.Serial(args.port,115200,timeout=6) as board, args.frames.open('rb') as frames:
    print('Startup sample 8',end='  ',flush=True)
    receive(board)
    index=0
    while frame:=frames.read(784):
        print('Frame',index,end='  ',flush=True)
        board.write(frame)
        receive(board)
        index+=1
