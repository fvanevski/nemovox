from scripts import qualify_checkpoint_integrity as i


def test_chunk_hashes_and_identity(tmp_path,monkeypatch):
    import hashlib
    monkeypatch.setattr(i,"CHUNK",8)
    p=tmp_path/"asset";p.write_bytes(b"abcdefghijk")
    a=i.observe(p,4);b=i.observe(p,8)
    assert a["stable_stat"] and b["stable_stat"] and a["bytes_read"]==11
    assert a["sha256"]==b["sha256"]==hashlib.sha256(b"abcdefghijk").hexdigest()
    assert a["chunks_sha256"]==[hashlib.sha256(b"abcdefgh").hexdigest(),hashlib.sha256(b"ijk").hexdigest()]
    p.write_bytes(b"abcdXfghijk")
    assert i.observe(p,4)["chunks_sha256"][0]!=a["chunks_sha256"][0]
