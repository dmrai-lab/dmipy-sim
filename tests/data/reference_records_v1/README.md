A `records/source.json` as the reference-pack protocol wrote it BEFORE a record carried `record_version`: the
publication's name is under the key `family`. It is the real output of the writer's own `source` stage
(`make_fixture.py`, run at commit 01838d3 against the synthetic publication of the protocol's tests, whose test module was
then named `test_reference_family.py`), copied unedited together with the licence copy it points to; `SHA256SUMS`
holds its digest. The reader routes on `record_version` and reads this as history: the file is never rewritten.
