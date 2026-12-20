"""Reuse two complete decoder chunks only where the previous window is still locked."""


def install():
    import mlx.core as mx
    from acemusic.backend.mlx.audio_decoder import AceMusicFlashAudioDecoder
    from acemusic.timeline import CONTEXT, WINDOW_FRAMES

    decode = AceMusicFlashAudioDecoder.decode

    def cached(self, latent, *, start_sample=0):
        prior = getattr(self, "_f4_tail", None)
        self._f4_tail = None
        spl = self.samples_per_latent
        # The second chunk ends at frame 208. Require 32 more unchanged frames for context.
        if (prior is not None and not start_sample and len(latent) > CONTEXT
                and (self.chunk, self.overlap) == (128, 32)
                and mx.array_equal(latent[:240], prior[0]).item()):
            cut = 208 * spl
            pcm = mx.concatenate((prior[1], decode(self, latent, start_sample=cut)))
        else:
            pcm = decode(self, latent, start_sample=start_sample)
        if len(latent) == WINDOW_FRAMES and len(pcm) >= CONTEXT * spl:
            self._f4_tail = (latent[-CONTEXT:-16], pcm[-CONTEXT * spl:-48 * spl])
        return pcm

    AceMusicFlashAudioDecoder.decode = cached
