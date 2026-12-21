"""Copy the 30 GB OpenVid benchmark datasets from the SeaweedFS bucket to local disk (/tmp/lb_ray).
Source is the SAME bytes used for the S3 runs, so local and S3 results compare like for like.
  ov_rg64/data.lance  (Lance, 1 fragment)      ov_rg64/data.parquet (Parquet, 64 rows/row-group)
  ov_rg1/data.parquet (Parquet, 1 row/row-group)   -- the Lance copy in ov_rg1 is identical to ov_rg64's, skipped.
"""
import os, sys, time
import pyarrow.fs as pafs

DST = "/tmp/lb_ray"
s3 = pafs.S3FileSystem(access_key="minioadmin", secret_key="minioadmin", scheme="http",
                       endpoint_override="localhost:8333", region="us-east-1")
loc = pafs.LocalFileSystem()
for rel in ("ov_rg64/data.lance", "ov_rg64/data.parquet", "ov_rg1/data.parquet"):
    t = time.time(); dst = f"{DST}/{rel}"; os.makedirs(os.path.dirname(dst), exist_ok=True)
    if s3.get_file_info(f"bench/{rel}").type == pafs.FileType.Directory:
        pafs.copy_files(f"bench/{rel}", dst, source_filesystem=s3, destination_filesystem=loc, chunk_size=64 << 20)
    else:
        pafs.copy_files(f"bench/{rel}", dst, source_filesystem=s3, destination_filesystem=loc, chunk_size=64 << 20)
    print(f"{rel}: {time.time()-t:.0f}s", flush=True)
print("done")
