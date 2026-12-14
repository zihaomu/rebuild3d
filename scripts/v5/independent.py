"""Acquire only the pre-registered original photos from a public sample ZIP. No sidecar depth."""
from pathlib import Path
import struct
import subprocess
import zipfile
import zlib
from freeze import OUT, inspect, sha
from uuid import UUID

source='https://download.agisoft.com/datasets/depth_images.zip'
central=OUT/'depth-central.bin'
if not central.exists():
    subprocess.run(['curl', '--max-time', '60','-fsSL','--range','293518153-293583688',
                    '--max-filesize','65536',source,'-o',str(central)], check=True)
if central.stat().st_size != 65536 or sha(central) != 'bf49b3c3e49eb90533bbf9f6d753348bca41e16c34f0932fc768871f127f7090':
    raise ValueError('Sample ZIP directory changed')
dest=OUT/'agisoft'
dest.mkdir(exist_ok=True)
with zipfile.ZipFile(central) as f:
    rows=[e for e in f.infolist() if e.filename.startswith('depth_images/Depthimages/IMG_') and e.filename.endswith('.JPG')]
assert len(rows)==29
photos=[]
for i in [0,4,8,12,16,20,24,28]:
    e=rows[i]
    path=dest/Path(e.filename).name
    assert e.compress_type==8 and e.file_size<5000000
    start=e.header_offset+293583689-central.stat().st_size
    if not path.exists():
        end=start+e.compress_size+512
        buf=subprocess.check_output(['curl','--retry','2','--max-time','60','-fsSL','--range',f'{start}-{end}',
                                     '--max-filesize',str(end-start+1),source])
        assert buf[:4]==b'PK\x03\x04'
        offset=30+sum(struct.unpack_from('<HH',buf,26))
        assert buf[30:30+len(e.filename)].decode()==e.filename
        raw=zlib.decompress(buf[offset:offset+e.compress_size],-15)
        assert len(raw)==e.file_size and zlib.crc32(raw)==e.CRC
        with path.open('xb') as fp:
            fp.write(raw)
    assert zlib.crc32(path.read_bytes())==e.CRC
    digest=sha(path)
    photos.append(dict(name=path.name,sourceSHA256=digest,id=str(UUID(digest[:32])).upper(),sourcePath=str(path)))
    print(i,path.name,digest,flush=True)
inspect('I',photos)
