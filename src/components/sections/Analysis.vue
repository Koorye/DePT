<script setup>
import SectionHead from '../SectionHead.vue'
</script>

<template>
  <section id="analysis" class="sec">
    <SectionHead
      index="05"
      kicker="Analysis"
      title="What moves the number"
      lede="Ablation, cost, and failure cases — the part of the paper that explains why DePT works and where it does not."
    />

    <div class="subhead">
      <h3>Component ablation</h3>
      <p class="subhead__meta">CoOp · 11 datasets</p>
    </div>

    <p class="table-label">Table 01 · Average accuracy over 11 datasets</p>
    <div class="table-wrap">
      <table class="result-table">
        <thead>
          <tr>
            <th scope="col">Setting</th>
            <th scope="col">Base</th>
            <th scope="col">New</th>
            <th scope="col">H</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>ITM head only (baseline)</td>
            <td>81.50</td>
            <td>69.77</td>
            <td>75.18</td>
          </tr>
          <tr>
            <td>+ CAT head</td>
            <td>82.14 <span class="gain">+0.64</span></td>
            <td>71.82 <span class="gain">+2.05</span></td>
            <td>76.63 <span class="gain">+1.45</span></td>
          </tr>
          <tr class="is-best">
            <td>+ test-time fusion (DePT)</td>
            <td>83.66 <span class="gain">+2.16</span></td>
            <td>71.82 <span class="gain">+2.05</span></td>
            <td>77.29 <span class="gain">+2.11</span></td>
          </tr>
        </tbody>
      </table>
    </div>
    <p class="table-note">
      H is the harmonic mean of base and new accuracy. The CAT head lifts both base and new
      accuracy; test-time fusion adds another 1.52 points on the base task. Shared cwT layers, an
      ITM classifier inside CAT, and image-only CAT all underperform the proposed two-head design.
    </p>

    <div class="subhead analysis__subhead">
      <h3>Computational cost</h3>
      <p class="subhead__meta">V100 · CoOp baseline</p>
    </div>

    <p class="table-label">Table 02 · Cost of adding DePT</p>
    <div class="table-wrap">
      <table class="result-table">
        <thead>
          <tr>
            <th scope="col">Method</th>
            <th scope="col">Learnable</th>
            <th scope="col">Train</th>
            <th scope="col">Infer</th>
            <th scope="col">Memory</th>
            <th scope="col">H</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>CoOp</td>
            <td>8K</td>
            <td>105 min</td>
            <td>2.78 ms</td>
            <td>11264 MB</td>
            <td>75.18</td>
          </tr>
          <tr class="is-best">
            <td>+ DePT</td>
            <td>+(2 + N/2)K</td>
            <td>+0 min</td>
            <td>+0 ms</td>
            <td>+2 MB</td>
            <td>77.29 <span class="gain">+2.11</span></td>
          </tr>
        </tbody>
      </table>
    </div>
    <p class="table-note">
      N is the number of classes in the base task. In the paper's setup the extra cost is about
      2 MB; training and inference time are unchanged at the reported precision.
    </p>

    <div class="subhead analysis__subhead">
      <h3>Generalization beyond base-to-new</h3>
      <p class="subhead__meta">4 / 8 / 16 shots · cross-dataset · domain</p>
    </div>
    <div class="prose analysis__copy">
      <p>
        <strong>All six baselines improve.</strong> Across CoOp, CoCoOp, KgCoOp, MaPLe, VPT and
        PromptSRC, DePT raises base accuracy by 1.31–3.17 points and new-task accuracy by
        0.71–2.23 points, with no base–new tradeoff. The average harmonic mean of CoOp moves from
        75.18 to 77.29.
      </p>
      <p>
        <strong>Cross-dataset.</strong> With ImageNet as the source, CoOp improves from 71.80 to
        72.63 on the source and from 64.40 to 65.02 averaged over the ten target datasets. The
        same pattern holds for the other five baselines.
      </p>
      <p>
        <strong>Few-shot and domain shift.</strong> The gains persist at 4, 8 and 16 shots, and
        in the domain-generalization and adapter-tuning settings reported in the supplementary
        material. λ = 0.7 is the best balance; removing the ITM head (λ = 1.0) hurts new-task
        accuracy sharply, and DePT improves the baseline from epoch 2 onward.
      </p>
    </div>

    <div class="subhead analysis__subhead">
      <h3>Failure cases</h3>
      <p class="subhead__meta">What the paper does not solve</p>
    </div>
    <div class="prose analysis__copy">
      <p>
        On OxfordPets, DePT does not bring clear gains to most baselines. The paper attributes
        this to fixed hyperparameters across datasets and baselines, and to the small category
        shift between OxfordPets and CLIP's pretraining data. More broadly, DePT adds
        <span class="formula">(2 + N/2)K</span> parameters and about 2 MB of memory, and the
        test-time fusion is used for the base task; new tasks still rely on the ITM head alone.
      </p>
    </div>
  </section>
</template>

<style scoped>
.subhead {
  margin-top: 2.1rem;
}

.analysis__subhead {
  margin-top: 2.6rem;
}

.table-label {
  margin: 1rem 0 0.45rem;
  color: var(--accent);
  font-family: var(--ff-mono);
  font-size: 0.62rem;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}

.table-wrap {
  overflow-x: auto;
  margin-top: 0.3rem;
}

.result-table {
  width: 100%;
  border-collapse: collapse;
  color: var(--ink-soft);
  font-size: 0.8rem;
  line-height: 1.45;
}

.result-table th,
.result-table td {
  padding: 0.55rem 0.6rem;
  border-bottom: 1px solid var(--line);
  text-align: right;
  white-space: nowrap;
}

.result-table th:first-child,
.result-table td:first-child {
  padding-left: 0;
  text-align: left;
  white-space: normal;
}

.result-table thead th {
  color: var(--ink-mute);
  font-family: var(--ff-mono);
  font-size: 0.58rem;
  font-weight: 500;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  border-bottom-color: var(--line-strong);
}

.result-table tbody tr:last-child td {
  border-bottom: 0;
}

.result-table .is-best td {
  color: var(--ink);
}

.gain {
  margin-left: 0.3rem;
  color: var(--accent);
  font-family: var(--ff-mono);
  font-size: 0.7rem;
}

.table-note {
  margin: 0.55rem 0 0;
  color: var(--ink-mute);
  font-size: 0.72rem;
  line-height: 1.55;
}

.analysis__copy {
  margin-top: 0.35rem;
}

.analysis__copy p {
  margin-bottom: 1em;
}

.formula {
  color: var(--ink);
  font-family: var(--ff-mono);
  font-size: 0.88em;
}

@media (max-width: 640px) {
  .result-table {
    font-size: 0.74rem;
  }

  .result-table th,
  .result-table td {
    padding: 0.48rem 0.45rem;
  }
}
</style>
