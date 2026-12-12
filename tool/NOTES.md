# ShoalKmer 0.1.0

ShoalKmer groups DNA contigs on the CPU. It learns a sequence distance from
the assembly, builds genome profiles from long contigs, then classifies the
remaining contigs and checks their end connections. The output contains one
bin label per assigned contig. No sequences or reference labels are bundled.

## Algorithm

### Sequence features and calibration

A rolling two-bit encoder counts five-base words, breaking the window at
non-ACGT bases. It ignores whitespace and accepts lowercase. It pools
reverse complements into 512 counts, with a scale factor for counts that
would overflow the 16-bit storage. Averaging the prefix and suffix margins
gives counts for 136 strand-independent four-base words. I add 0.22 per
four-mer, normalize by the sum and take square roots.

ShoalKmer samples up to 9,000 pairs of adjacent windows from within contigs.
The default minimum training record size is 8,000 bytes, reduced to 4,000
or 2,000 on highly fragmented inputs. Longer records can contribute several
examples. Each side spans at most 22,000 FASTA bytes. For each example it
forms two vectors from the four-mer profiles.

- The difference is scaled by the square root of the product of the two
  lengths divided by their sum. Its squared norm is clipped at 135 by
  rescaling the vector. The second moment of these vectors measures local
  variation and sampling noise.
- The average profile describes a region of the assembly. Its centered
  covariance measures variation across regions.

Let U be the within-contig second moment with a diagonal ridge and C
the covariance of region averages. The quadratic metric is
`inverse(U) - 0.935 * inverse(U + 5500 C)`. It downweights directions that
vary a lot within one contig and retains more weight on directions that
distinguish regions. A Cholesky factor maps the profiles into Euclidean
coordinates. A deterministic shuffle holds out up to 1,300 pairs to
calibrate the distance using the middle half of the observed squared
distances. A nominal scale handles insufficient variation. All estimates
are fitted anew on the input. The constants and cutoffs are heuristics.

I retain a second measure of composition for difficult matches. Within each
central triplet, the four possible left bases and four right bases give a
4 by 4 table. I subtract the counts expected if the flanks were independent
given the triplet, then scale by the square root of the expected count and
sequence length. Agreement between two sets of these residuals provides a
check on a proposed merge. A finite-count correction reduces the influence
of sampling noise in small groups.

### Depth and length

Each coordinate of the coverage vector is the square root of the mean depth
in one sample. The table already supplies the required measurements. I skip
the redundant total and the per-base variance columns. There is no BAM
decoding in the binner. Zero depth is retained.

The radial squared difference is the square of the difference of vector
norms. Subtracting it from squared Euclidean distance gives a nonnegative
term for changes in the relative sample profile. The two terms are divided
by separate noise estimates. Both include 84 times the sum of the two
reciprocal effective lengths, plus small floors depending on abundance.
The radial term allows more variation from common scaling of all samples.
With one sample only the radial difference contributes. For two zero-depth
contigs the comparison relies on sequence and, where available, end matches.

Effective length uses `max(length - 180, 500)` bases. Composition distances
also use reciprocal lengths and a floor so evidence from a very long
contig cannot grow without bound. Models track total weight, number of
members and the base-weighted average member length. When comparing pooled
models, part of the noise at that typical length is retained. This matters
when the initial clustering divided a genome into groups of short pieces
by selecting opposite tails of a noisy distribution.

### Clustering and refinement

1. Process contigs in decreasing length, pooling first at 18 kb, then at
   7.5 kb, then at a cutoff around 3.2 kb that falls toward 1.5 kb on
   fragmented inputs. A contig joins the best group passing both a depth
   test and a sequence test, or starts a new group. Means are weighted
   by bases. A bucket index on coverage norm and a lower bound using up to
   three coordinates screen candidates before the full distance calculation.
   Periodic pruning keeps the largest provisional groups if their count
   exceeds `1800 + floor(assembly bases / 430000)`.
2. Pool provisional groups in decreasing size after each band. Allow
   broader sequence variation for very close multi-sample profiles. Check
   five-mer residual agreement for candidate pairs of at least 85 kb each.
   For sufficiently supported groups, project members onto the line
   between centers. Narrow, well-separated depth modes are evidence
   against joining strains. A group supported by only a few long pieces
   has more leeway in composition. Retain groups of at least 125 kb,
   preserving the largest group if all are smaller.
3. Refit using confident assignments from contigs of at least 6 kb,
   extending to 1.6 kb when few reach 6 kb. Downweight outlying
   observations, discard weak groups below 115 kb with the same fallback,
   and reconsider merges. The assignment cost adds logarithmic penalties
   for radial, profile and four-mer discrepancies, a correction for
   prototype uncertainty and a small preference for larger groups.
   With one or two samples, close races among the four best candidates
   also use five-mer residuals with a capped influence.
4. Score all contigs, including short ones. Leave implausible matches and
   close ties below 5 kb unassigned pending the link check. A last-resort
   singleton for the longest contig keeps the output usable if nothing
   passed.
5. Estimate a likely overlap length from the mode of shared oriented
   terminal prefix lengths between 31 and 255 bases. Without enough
   evidence, skip this step. Group ends by a canonical 64-bit hash at
   the selected length, ignoring groups with more than six ends. Two
   synchronous voting passes use the labels, lengths and confidence of
   neighbors. Oppositely oriented matches carry more weight than branches
   with the same orientation. Distinct supporting neighbors can recover a
   short, high-depth repeat whose relative profile fits. Competing votes,
   profile incompatibility and long confident assignments limit changes.

## Workflow

### Files and execution

- `build.sh` builds `shoal.cpp` with C++17 and OpenMP, writing `shoal`
  alongside the sources. Build on the execution host because the compiler
  tunes instructions for its CPU. No package downloads are needed.
- `run.sh` sets passive OpenMP waiting and starts the binary. The five
  arguments, in order, are FASTA, depth TSV, BAM manifest or `-`, output
  TSV and CPU thread limit. The manifest is accepted for CLI compatibility
  and can be absent when `-` is passed. It is never opened.
- `shoal.cpp` maps the uncompressed FASTA, matches depth rows by the first
  header token, sets the OpenMP thread count, runs the stages and writes
  headerless `contig<TAB>bin` rows in input order. Contig names are used
  for matching and output only.
- `signature.h` counts words, learns the metric and transforms features.
  `context.h` implements the five-mer residuals. `cluster.h` builds and
  refits groups, then assigns contigs. `links.h` infers overlaps and
  updates assignments. Feature extraction, covariance calculations and
  larger assignment passes use CPU threads. The greedy group updates are
  serial. There is no GPU stage.
- `tool.json` declares the CPU DNA profile.

The following commands were run from `work/`. The build is separate from
the timed program. The verification helper is reproduced below and is
only used for development.

```sh
binner/build.sh
python verify.py | tee times.log
/usr/bin/time -f 'peak RSS %M KiB' binner/run.sh ../dev/mini/contigs.fna ../dev/mini/depth.tsv ../dev/mini/bams out.tsv 8
cmp out.tsv out0.tsv
python invariant.py | tee invariants.log
bash sanitize.sh
```

### Local verification helper

The supplied `../score.py` imports `nbb.contiguity`, which was unavailable
in the development environment. Running it directly with `runpy` raised
`ModuleNotFoundError`. I left the scorer unchanged and registered the
missing functions in memory for local checks. The fallback uses the stated
2 kb cutoff and 50 kb cap and an ordinary base-weighted N50. Results below
are local `score_run` results with that fallback. The scorer and this
helper are independent of the binner.

```python
from pathlib import Path
from statistics import median
from time import perf_counter
import runpy, subprocess, sys, types

try:
    import nbb.contiguity
except ModuleNotFoundError:
    helper = types.ModuleType("nbb.contiguity")
    def n50(lengths):
        left = sum(lengths)
        for x in sorted(lengths, reverse=True):
            left -= 2*x
            if left <= 0:
                return x
        return 0
    def capped(lengths, denom):
        credit = sum(x*min(x,50000) for x in lengths if x>=2000)
        return credit/(50000*denom) if denom else 0.
    helper.n50, helper.capped_contiguity = n50, capped
    sys.modules["nbb.contiguity"] = helper

score_run = runpy.run_path("../score.py")["score_run"]
dev = Path("../dev/mini")
bams = (dev/"bams").read_text().splitlines()
table = [line.split() for line in (dev/"depth.tsv").read_text().splitlines()]
cases = [(dev/"depth.tsv",dev/"bams")]
for j, name in enumerate(bams):
    depth, bam = Path(f"d{j}.tsv"),Path(f"m{j}")
    bam.write_text(str(dev/name)+"\n")
    k = 3+2*j
    with depth.open("w") as f:
        for i,row in enumerate(table):
            print(*row[:2], row[k if i else 2], *row[k:k+2], sep="\t", file=f)
    cases.append((depth,bam))

times = [[] for _ in cases]
previous = {}
for rep in range(21):
    for j in range(len(cases)):
        i = (rep+j)%len(cases)
        depth, bam = cases[i]
        out = Path(f"out{i}.tsv")
        args = ["binner/run.sh", dev/"contigs.fna", depth, bam, out, "8"]
        start = perf_counter()
        subprocess.run(args,check=True)
        times[i].append(1000*(perf_counter()-start))
        rows = out.read_bytes()
        assert previous.setdefault(i,rows)==rows
for i,t in enumerate(times):
    r = score_run(dev,Path(f"out{i}.tsv"),dev,None)
    print(i, *(round(x,3) for x in (min(t),median(t),max(t))),
          r["n_contigs_scored"], r["n_bins_emitted"], r["bins_high"],
          r["bins_chimeric"], r["hq_contiguity_per_genome"], r["ari_bp"],
          r["missing_pooled_pct"], r["overshoot_pooled_pct"])
```

### Additional development commands

The scripts named here were scratch files in `work/`. Their outputs stayed
outside the submission. `measure.py` used the same helper formulas, sample
column selection, `subprocess.run` timing and `score_run` as `verify.py`,
looping over repeated runs for each case in turn. Early feature experiments
compared distances on the supplied contigs and their subsequences.

```sh
python examine.py
python graph.py
python pair.py
OPENBLAS_NUM_THREADS=1 python testfeatures.py
OPENBLAS_NUM_THREADS=1 python linear.py
OPENBLAS_NUM_THREADS=1 python window.py
OPENBLAS_NUM_THREADS=1 python higher.py
OPENBLAS_NUM_THREADS=2 python win2.py
binner/build.sh && python measure.py && python measure.py 9
python errors.py
python pieces.py && python stress.py
python residual.py
python correlations.py
python paired.py 11 binner binner+PASSIVE v2+PASSIVE v2
OPENBLAS_NUM_THREADS=1 python timing.py
OMP_WAIT_POLICY=PASSIVE bash devtests.sh > trials8
```

`pieces.py` split each mini sequence into equal parts using
`max(1, round(length / target))` with half-up rounding, for targets
50, 20, 8, 4 and 2 kb. It inherited each parent's development label only
for scoring. It approximated depth from the supplied BAMs by summing read
lengths at alignment midpoints in each part, excluding unmapped, secondary
and supplementary records, and dividing by part length. It duplicated the
depth into the unused variance field. No new sequence data were generated.
`stress.py` scored these derived views and the original mini input with
all samples, each individual sample and an experimental build that ignored
depth. For the latter it passed the same FASTA and a table with depth
disabled inside the experimental program. The experimental build is outside
the submission. `devtests.sh` ran the following commands.

```sh
#!/bin/bash
set -e
binner/build.sh
sed 's/readseq(fasta.view(),argv\[2\]);/readseq(fasta.view(),argv[2]);ns=1;for(auto\& c:ct)c.x.d={};/' binner/shoal.cpp > nocover.cpp
g++ -std=c++17 -O3 -march=native -ffp-contract=fast -fno-math-errno -fopenmp -DNDEBUG -Ibinner nocover.cpp -o nocover
python measure.py 3
python stress.py ../dev/mini p50000 p20000 p8000 p4000 p2000
```

`invariant.py` tested wrapped lowercase sequence with header descriptions
in the original, decreasing-length and shuffled orders, including a
reverse-complemented shuffle. It compared one-thread and eight-thread
output bytes for each input and rescored against the original truth.
`sanitize.sh` checked both the original and the shortest derived view.

```sh
#!/bin/bash
set -e
g++ -std=c++17 -O1 -g -Wall -Wextra -Wshadow -fopenmp -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer binner/shoal.cpp -o checked
export OMP_WAIT_POLICY=PASSIVE
for p in ../dev/mini p2000; do
  ./checked "$p/contigs.fna" "$p/depth.tsv" - checked.tsv 8
  cut -f1-5 "$p/depth.tsv" > check1.tsv
  ./checked "$p/contigs.fna" check1.tsv - checked.tsv 8
done
```

### Rebuild check

After moving the development binary out of the submission, I copied
the source tree, built it in place and compared the new executable's
output on the four-sample input and the first single-sample input.
Both comparisons were byte-identical.

```sh
mv binner/shoal final-development-binary
cp -R binner clean-copy
(cd clean-copy && sh build.sh)
clean-copy/run.sh ../dev/mini/contigs.fna ../dev/mini/depth.tsv ../dev/mini/bams rebuilt.tsv 8
cmp out.tsv rebuilt.tsv
(cd clean-copy && sh run.sh ../../dev/mini/contigs.fna ../d0.tsv - ../rebuilt1.tsv 1)
cmp out1.tsv rebuilt1.tsv
```

## References

No external research references, pretrained models or third-party binning
implementations were used. I used the supplied task description, development
data and scoring module for the interface, design checks and measurements.

## Development results

### Original mini assembly

I measured elapsed time around each complete invocation of `run.sh` with
eight CPU threads. There were 21 launches per case in rotating order.
The timings include process startup, all feature work and TSV writing.
They exclude compilation, preparing the single-sample views and scoring.
The input files had been read previously and host load varied.

| Depth supplied | Minimum ms | Median ms | Maximum ms | HQ bins | HQ contiguity per genome |
|---|---:|---:|---:|---:|---:|
| All four | 9.280 | 12.952 | 37.172 | 6 | 0.916056 |
| S1 | 9.539 | 11.640 | 37.792 | 6 | 0.916056 |
| S2 | 9.948 | 12.427 | 55.680 | 6 | 0.916056 |
| S3 | 9.867 | 13.270 | 31.584 | 6 | 0.916056 |
| S4 | 9.701 | 14.813 | 30.954 | 6 | 0.916056 |

Each case assigned all 187 contigs, emitted six bins, recovered all six
genomes, and had zero chimeric bins, zero pooled missing and overshoot,
and base-weighted ARI of 1.0. Repeats of each case produced identical
output bytes. The contiguity score remains below one because of the
supplied contig lengths. Peak RSS from a separate four-sample invocation
was 14,464 KiB.

### Tradeoffs and diagnostic checks

An early greedy baseline using square-root four-mer frequencies and
square-root depth already recovered six HQ bins with all samples. In nine
launches its median was 7.463 ms. HQ contiguity was 0.913988, pooled missing
was 0.4022% and overshoot was 0.0992%. The final version spends additional
time on learning the distance, reconsidering groups and checking links.
These timing series were measured at different times. They do not isolate
the cost of individual changes. In an interleaved 11-run experiment on
an intermediate build, passive OpenMP waiting reduced the four-sample
median from 97.911 ms to 24.264 ms during heavy contention. This observation
motivated the setting in `run.sh`.

In the derived fragment tests the final build recovered all six HQ bins
for every target with either four samples or any one sample. At 2 kb,
pooled missing was 0.2739% with four samples and ranged from 0.6871% to
1.6621% across the individual samples. With all depth disabled, the
original assembly still gave six HQ bins. The 4 kb and 2 kb views gave
four HQ bins each and one chimeric bin each. These are stress tests of
the same six genomes, with approximate depths. They are not independent
benchmark results.

All 20 input-variant checks retained six HQ bins and produced identical
output across thread counts for the same input. On one shuffled order
two individual-sample runs left some short sequence unassigned (0.0180%
and 0.0167% missing). The sanitizer checks completed without reported
address or undefined-behavior errors.

## Limits

- This is CPU-only and expects ordinary uncompressed DNA FASTA and the
  specified alternating mean and variance columns. The implementation
  uses at most the first 16 sample means. It assumes unique contig IDs.
- Related strains with similar abundance, highly variable genome
  composition, very short contigs and genomic regions with unusual
  coverage remain difficult. The greedy seeds can split or merge genomes.
  Very small genomes may have insufficient support to retain a prototype.
  Bins are not validated by marker genes.
- End matching relies on a dominant assembly overlap, uses hashes and
  can be confounded by conserved repeats. The method does not use paired
  alignments. When no usable overlap is detected this source of evidence
  disappears.
- Memory includes mapped FASTA pages, per-contig profiles and end links.
  Search time depends on the number and similarity of candidate groups.
  Worst-case pooling can be quadratic in provisional group count. Final
  classification scans a compact summary of each surviving group per
  contig.
- Execution on the hidden assemblies, large-scale memory and runtime,
  performance on eukaryotes or a real spiked background, and head-to-head
  comparisons were not measured. Only mini was supplied for development
  and running reference binners was excluded. Single-sample measurements
  here use the same mini assembly and truth. They cannot establish
  performance on the hidden coverage-ablation tier.

