# RA-FM method

## Motivation

Standard Flow-SLM conditional flow matching supervises velocity at a randomly sampled
ground-truth interpolation state. At inference, however, the model is evaluated on
states produced recursively by its own ODE solver. RA-FM directly supervises speech
dynamics on those rollout states, without changing the inference architecture.

For clean future acoustic latent sequence \(Y\), Gaussian source \(X_0\), flow time
\(\tau\), and \(\sigma_{\min}>0\), Flow-SLM uses

\[
X_\tau = [1-(1-\sigma_{\min})\tau]X_0 + \tau Y,
\qquad
u_\tau = Y-(1-\sigma_{\min})X_0,
\]

and trains conditional velocity \(v_\theta\) with

\[
\mathcal L_{\mathrm{CFM}}
= \mathbb E\left[\|v_\theta(X_\tau,\tau,c)-u_\tau\|_2^2\right].
\]

## Inference-matched rollout

Starting from \(\widetilde X^{(0)}=0.8\epsilon\), \(\epsilon\sim\mathcal N(0,I)\),
RA-FM unrolls \(K\) Euler steps. With CFG scale \(\gamma=0.3\),

\[
\bar v_\theta(x,\tau,c)
=v_\theta(x,\tau,c)+\gamma\bigl[v_\theta(x,\tau,c)-v_\theta(x,\tau,\varnothing)\bigr],
\]
\[
\widetilde X^{(k+1)}
=\widetilde X^{(k)}+\frac{1}{K}
  \bar v_\theta\!\left(\widetilde X^{(k)},\frac{k}{K},c\right),
\qquad
\widetilde X=\widetilde X^{(K)}.
\]

The rollout keeps its autograd graph. Consequently, for any rollout loss
\(\mathcal L_R\), gradients include every solver state:

\[
\frac{\partial\mathcal L_R}{\partial\theta}
=\frac{\partial\mathcal L_R}{\partial\widetilde X^{(K)}}
 \sum_{j=0}^{K-1}
 \left(\prod_{r=j+1}^{K-1}
 \frac{\partial\widetilde X^{(r+1)}}{\partial\widetilde X^{(r)}}\right)
 \frac{\partial\widetilde X^{(j+1)}}{\partial\theta}.
\]

## Speech-dynamics supervision

Let \(\Delta X_t=X_t-X_{t-1}\),
\(\Delta^2X_t=X_t-2X_{t-1}+X_{t-2}\), and let \(M\) select valid future
frames. RA-FM aligns

\[
\mathcal L_{\mathrm{mot}}
=\operatorname{mean}_M\|\Delta\widetilde X_t-\Delta Y_t\|_1,
\]
\[
\mathcal L_{\mathrm{var}}
=\operatorname{mean}_M\|\Delta^2\widetilde X_t-\Delta^2Y_t\|_1,
\]
\[
\mathcal L_{\mathrm{dir}}
=\operatorname{mean}_M\left[1-cos(\Delta\widetilde X_t,\Delta Y_t)\right].
\]

The boundary term prepends the final two clean prefix latents to both the generated
and reference future, then applies motion and variation errors over the first
\(B=16\) future frames. Thus its first displacement crosses the actual
prefix-to-continuation splice:

\[
\mathcal L_{\mathrm{bdry}}
=\mathcal L_{\mathrm{mot}}^{(B)}+0.5\mathcal L_{\mathrm{var}}^{(B)}.
\]

The rollout objective and total objective are

\[
\mathcal L_R
=\mathcal L_{\mathrm{mot}}+0.5\mathcal L_{\mathrm{var}}
 +0.1\mathcal L_{\mathrm{dir}}+\mathcal L_{\mathrm{bdry}},
\]
\[
\mathcal L_{\mathrm{RA\text{-}FM}}
=\mathcal L_{\mathrm{CFM}}+\mathcal L_{\mathrm{pointwise}}+\lambda_R\mathcal L_R.
\]

Here \(\mathcal L_{\mathrm{pointwise}}\) denotes the inherited TCFM
teacher-forced trajectory/boundary terms. \(\lambda_R\) is calibrated per run so
the rollout-to-CFM FlowHead gradient-norm ratio is 0.10 at initialization. Mimi,
RVQ, and the waveform decoder stay frozen; the Flow-SLM parameters remain trainable.

The current protocol uses teacher-forced causal context and oracle future semantic
tokens. It isolates within-frame ODE-state mismatch and is not a fully free-running
solution to autoregressive exposure bias.
