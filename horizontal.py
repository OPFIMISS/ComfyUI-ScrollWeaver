from pathlib import Path
import re

import folder_paths
import numpy as np
import torch
from PIL import Image


STORY = '''A carved library shelf enters from the far left. Loose ivory pages drift into open turquoise water, folding into small paper fish.
A winged librarian floats in profile facing right, releasing one tiny golden paper fish. Her hair streams left.
Quiet open water. A sparse trail of tiny paper fish arcs gently rightward, with distant shelves below. Leave generous negative space.
An enormous blue whale emerges from the right facing left. Its eye reflects the approaching paper fish. The shoulder recedes into blue haze.
Beyond the wake, one tiny paper boat floats beside white coral at the far right. The empty library fades into blue.'''

def previous_file(series, name, size, step):
    root = Path(folder_paths.get_output_directory())
    pattern = re.compile(re.escape(series) + r'_\d+_\.png')
    if name:
        if not pattern.fullmatch(name):
            raise ValueError(f'Expected {series}_00001_.png, without a folder')
        candidates = [root/name]
    else:
        candidates = sorted((p for p in root.glob(series+'_*.png') if pattern.fullmatch(p.name)),
                            key=lambda p:p.stat().st_mtime_ns, reverse=True)
    for path in candidates:
        try:
            with Image.open(path) as im:
                if im.size == size:
                    print(f'[ScrollWeaver] {path.name} {size}')
                    return torch.from_numpy(np.array(im.convert('RGB'))).float()[None]/255
                # A newer, shorter stage invalidates stale descendants after rerolling.
                if not name and im.height == size[1] and im.width < size[0] and (size[0]-im.width)%step == 0:
                    break
        except OSError:
            if name: raise
    raise ValueError(f'Need {series}_*.png of size {size}. Run the preceding stage or select a file manually.')


def _seam_path(cost, height, first_cell, turn_cost):
    """Trace a connected path on a 4 px grid. cost is indexed by column, row."""
    scores = cost.numpy().copy()
    back = np.zeros(scores.shape, dtype=np.int8)
    for y in range(1, scores.shape[1]):
        p = np.pad(scores[:,y-1], 1, constant_values=np.inf)
        options = np.stack([p[:-2]+turn_cost, p[1:-1], p[2:]+turn_cost])
        back[:,y] = options.argmin(0)-1
        scores[:,y] += options.min(0)
    path = [int(scores[:,-1].argmin())]
    for y in range(scores.shape[1]-1,0,-1):
        path.append(path[-1]+int(back[path[-1],y]))
    line = torch.tensor(path[::-1],dtype=torch.float32)[None,None]
    return torch.nn.functional.interpolate(line,size=height,mode='linear',align_corners=False)[0,0]*4 + first_cell*4 + 2


def _continuation_mask(context, samples, pixel_width):
    # Pick a low-detail corridor BEFORE sampling. A wide grey mask mixes the
    # same old pixels into the denoised prediction at every diffusion step.
    F = torch.nn.functional
    h = context.shape[1]
    patch = context[:,:,-256:].permute(0,3,1,2)
    grid = F.avg_pool2d(patch,4)
    edges = sum(g.abs().mean(1,keepdim=True) for g in torch.gradient(grid,dim=(2,3)))
    risk = F.avg_pool2d(F.max_pool2d(edges,5,1,2),5,1,2,count_include_pad=False)[0,0].T
    y = torch.arange(h//4)*4+2
    guide = 112 + 23*torch.sin(y/91) + 12*torch.sin(y/39)
    x = torch.arange(16,44)[:,None]*4+2
    cost = risk[16:44] + .000008*(x-guide).square()
    lh,lw = samples.shape[-2:]
    boundary = _seam_path(cost,lh,16,.002) + context.shape[2]-256
    # Align to the VAE grid. Give each row at most one partially active cell.
    cell = pixel_width/lw
    coverage = torch.arange(1,lw+1)[None,:]-boundary[:,None]/cell
    return coverage.clamp(0,1)[None]


class Plan:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'vae':('VAE',),'stage':('INT',{'default':1,'min':1,'max':128}),
            'series':('STRING',{'default':'whale_letters'}),'previous':('STRING',{'default':''}),
            'width':('INT',{'default':1280,'min':512,'max':4096,'step':16}),
            'height':('INT',{'default':720,'min':512,'max':4096,'step':16}),
            'style':('STRING',{'multiline':True,'default':'One continuous side view of a submerged library, soft turquoise ambient light from the left, consistent depth and scale, no panels or lettering.'}),
            'story':('STRING',{'multiline':True,'default':STORY})},'optional':{'first_latent':('LATENT',)}}

    CATEGORY = 'ScrollWeaver'
    FUNCTION = 'prepare'
    RETURN_TYPES = ('LATENT','IMAGE','STRING','STRING')
    RETURN_NAMES = ('latent','previous_scroll','prompt','filename_prefix')

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float('nan')

    def prepare(self,vae,stage,series,previous,width,height,style,story,first_latent=None):
        lines = [s.strip() for s in story.splitlines() if s.strip()]
        if not 1 <= stage <= len(lines): raise ValueError(f'This story has {len(lines)} stages')
        if not re.fullmatch('[A-Za-z0-9_-]{1,64}',series): raise ValueError('Use ASCII letters, numbers, - or _ for series')
        if width%16 or height%16: raise ValueError('Use multiples of 16 for both dimensions')
        prompt = style.strip()+'\n'+lines[stage-1]
        if stage == 1:
            latent = first_latent if first_latent is not None else {'samples':vae.encode(torch.full((1,height,width,3),0.5))}
            return latent,torch.zeros(1,1,1,3),prompt,series
        step = width-256
        old = previous_file(series,previous.strip(),(width+(stage-2)*step,height),step)
        # Extra locked context is discarded after decoding, preserving the original step.
        extra = 256
        # Avoid propagating a single edge column or a dark vignette across the latent.
        # Use the recent water colour at each depth, smoothed vertically, and fade
        # into it only beyond the known pixels. All 512 context pixels stay intact.
        context = old[:,:,-512:]
        bank = context[:,:,-192:].mean(2,keepdim=True).permute(0,3,1,2)
        bank = torch.nn.functional.avg_pool2d(bank,(49,1),1,(24,0),count_include_pad=False)
        bank = bank.permute(0,2,3,1)
        fade = (torch.arange(1,step+1).float()/88).clamp_max(1)[None,None,:,None]
        continuation = torch.lerp(context[:,:,-12:].mean(2,keepdim=True),bank,fade)
        canvas = torch.cat((context,continuation),dim=2)
        samples = vae.encode(canvas)
        mask = _continuation_mask(context,samples,canvas.shape[2])
        return {'samples':samples,'noise_mask':mask},old,prompt,series



def balance_join(image, center, *, repair_alpha=None):
    # Repair the broad exposure trough as a separate layer, not by blurring RGB.
    # Estimate illumination on a coarse grid; bright lamps and small fish are outliers.
    F = torch.nn.functional
    radius = min(384, center, image.shape[2]-center)
    roi = image[:,:,center-radius:center+radius]
    h,w = roi.shape[1:3]
    rgb = roi.permute(0,3,1,2)
    luma = .2126*rgb[:,:1]+.7152*rgb[:,1:2]+.0722*rgb[:,2:]
    coarse = F.adaptive_avg_pool2d(luma.clamp(max=.68),(max(8,h//16),48))
    coarse = F.avg_pool2d(coarse,(5,5),1,2,count_include_pad=False)
    # Compare against a row-wise ramp between both banks. Never use a single
    # bright side to raise a naturally dark scene to the level of a window.
    left = coarse[:,:,:,3:10].median(3,keepdim=True).values
    right = coarse[:,:,:,-10:-3].median(3,keepdim=True).values
    x = torch.linspace(-1,1,48)[None,None,None,:]
    target = torch.lerp(left,right,((x+.74)/1.48).clamp(0,1))
    target = torch.minimum(target,torch.minimum(left,right)+.065)
    # Isolated shadows are not seams: require a trough on BOTH banks and
    # support in multiple rows. Clear water has much less local texture.
    depth = torch.minimum(left,right)-coarse
    support = ((depth-.008)/.032).clamp(0,1).mean(2,keepdim=True)
    confidence = ((support-.28)/.30).clamp(0,1)
    local = F.avg_pool2d(luma,9,1,4,count_include_pad=False)
    detail = F.adaptive_avg_pool2d((luma-local).abs(),coarse.shape[-2:])
    smooth = 1/(1+(detail/.017).square())
    # Correct only the vertically persistent part of a shallow colour dip.
    # A median over rows rejects local paper, fish and feather silhouettes.
    rgb_grid = F.adaptive_avg_pool2d(rgb,coarse.shape[-2:])
    rgb_grid = F.avg_pool2d(rgb_grid,(5,5),1,2,count_include_pad=False)
    residual = F.avg_pool2d(rgb_grid,(1,21),1,(0,10),count_include_pad=False)-rgb_grid
    stripe = residual.median(2,keepdim=True).values.clamp(-.028,.028)
    stripe = F.interpolate(stripe,(h,w),mode='bilinear',align_corners=False)
    lift = (target-coarse-.006).clamp(0,.115)*confidence*smooth
    lift *= ((depth+.002)/.024).clamp(0,1)
    lift = F.avg_pool2d(lift,(5,7),1,(2,3),count_include_pad=False)
    lift = F.interpolate(lift,(h,w),mode='bilinear',align_corners=False)
    u = torch.linspace(-1,1,w)[None,None,None,:]
    taper = ((1-u.abs())/.7).clamp(0,1)
    # Read both banks for statistics, but never retouch the locked context.
    # At a manual repair the actual curved paint mask defines the allowed area.
    envelope = taper.square()*(3-2*taper)
    if repair_alpha is None:
        x = torch.arange(w)+center-radius
        gate = ((x-(center-160))/96).clamp(0,1)
        envelope = envelope * (gate.square()*(3-2*gate))
    else:
        half = repair_alpha.shape[2]//2
        extent = min(half,radius)
        gate = torch.zeros_like(luma)
        gate[:,:,:,radius-extent:radius+extent] = repair_alpha[:,:,half-extent:half+extent].permute(0,3,1,2)
        envelope = envelope * gate
    lift *= envelope
    # Multiplicative correction preserves black silhouettes, hue and high-frequency texture.
    base = F.interpolate(coarse,(h,w),mode='bilinear',align_corners=False)
    gain = (lift/(base+.035)).clamp_max(.7)
    protect = ((.8-luma)/.45).clamp(0,1)*((luma-.012)/.055).clamp(0,1)
    # Do not stack both corrections on an already compensated trough.
    flat = F.interpolate(smooth,(h,w),mode='bilinear',align_corners=False)
    weight = envelope*protect*flat*(1-lift/.045).clamp(0,1)
    roi.copy_((rgb*(1+gain*protect)+stripe*weight).clamp(0,1).permute(0,2,3,1))
    return image


OVERLAP = 256
def stitch_plate(previous, segment):
    old, new = previous.transpose(1,2), segment.transpose(1,2)
    # Minimum-error path through the partially denoised overlap, at quarter resolution.
    a = old[:,-OVERLAP:]
    b = new[:,:OVERLAP]
    def pool(t):
        return torch.nn.functional.avg_pool2d(t.permute(0,3,1,2),4)[0]
    aa, bb = pool(a), pool(b)
    # Match a small local exposure shift and taper along the new tile.
    # Estimate VAE colour drift on the locked side only. The old 116..180 px
    # sample included newly invented objects, spreading their colours into a stripe.
    offset = (aa[:,3:12]-bb[:,3:12]).median(1,keepdim=True).values.clamp(-0.035,0.035)
    offset = torch.nn.functional.avg_pool2d(offset[None],(1,45),1,(0,22),count_include_pad=False)
    offset = torch.nn.functional.interpolate(offset,size=(1,new.shape[2]),mode='bilinear',align_corners=False).permute(0,2,3,1)
    falloff = ((416-torch.arange(new.shape[1]))/288).clamp(0,1)
    falloff = falloff.square()*(3-2*falloff)
    new = (new+offset*falloff[None,:,None,None]).clamp(0,1)
    b = new[:,:OVERLAP]
    bb = pool(b)
    cost = (aa-bb).abs().mean(0)
    for t in (aa,bb):
        cost += 0.45 * sum(g.abs().mean(0) for g in torch.gradient(t,dim=(1,2)))
    # Penalize crossing a narrow line even if its average intensity matches
    # the other tile. Spread the penalty over the final blending radius.
    F = torch.nn.functional
    peak = F.max_pool2d((a-b).abs().amax(-1,keepdim=True).permute(0,3,1,2),4)
    cost += .32*F.max_pool2d(peak,5,1,2)[0,0]
    prior = .000055*(torch.arange(12,54)[:,None]-26).square()
    seam = _seam_path(cost[12:54]+prior,new.shape[2],12,.006)
    delta = torch.arange(OVERLAP)[:,None]-seam
    # Blend broad colour gradients more slowly than fine detail to avoid double contours.
    def ramp(radius):
        t = (delta/(2*radius)+0.5).clamp(0,1)
        return (t*t*(3-2*t))[None,:,:,None]
    # Three scales: preserve fine silhouettes, blend medium-scale paint,
    # and interpolate only slowly varying illumination across the full band.
    def difference(ks):
        z = (bb-aa)[None]
        for _ in range(2):
            z = F.avg_pool2d(z,ks,1,ks//2,count_include_pad=False)
        return F.interpolate(z,size=a.shape[1:3],mode='bilinear',align_corners=False).permute(0,2,3,1)
    mid,low = difference(3),difference(13)
    light = ((torch.arange(OVERLAP).float()-44)/208).clamp(0,1)
    light = (light.square()*(3-2*light))[None,:,None,None]
    # An RGB offset alone is not a contour. Look for spatial variation of
    # the difference in a neighbourhood, so a smooth sky never gets a hard cut.
    change = (bb-aa)[None]
    spread = F.max_pool2d(change,9,1,4) + F.max_pool2d(-change,9,1,4)
    spread = F.avg_pool2d(spread.amax(1,keepdim=True),5,1,2,count_include_pad=False)
    spread = F.interpolate(spread,size=a.shape[1:3],mode='bilinear',align_corners=False)
    texture = ((spread.permute(0,2,3,1)-.035)/.105).clamp(0,1)
    texture = texture.square()*(3-2*texture)
    contrast = (a-b).abs().amax(-1,keepdim=True)
    edge = ((contrast-.045)/.14).clamp(0,1)*texture
    sharp = torch.lerp(ramp(8),ramp(2),edge)
    soft = torch.lerp(ramp(30),sharp,edge)
    agreement = 1/(1+((mid-low).abs().mean(-1,keepdim=True)/.055).square())
    correction = (mid*(soft-sharp)+low*(light-soft))*agreement*(1-edge)
    detailed = torch.lerp(a,b,sharp) + correction.clamp(-.065,.065)
    mixed = torch.lerp(torch.lerp(a,b,light),detailed,texture)
    # Assemble along the original width. Transposing a full accumulated canvas
    # back to contiguous NHWC would otherwise copy the entire scroll twice.
    return torch.cat([old[:,:-OVERLAP].transpose(1,2),mixed.clamp(0,1).transpose(1,2),
                      new[:,OVERLAP:].transpose(1,2)],2)



class Join:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'previous_scroll':('IMAGE',),'segment':('IMAGE',)}}

    CATEGORY = 'ScrollWeaver'
    FUNCTION = 'join'
    RETURN_TYPES = ('IMAGE',)

    def join(self,previous_scroll,segment):
        if segment.shape[0]!=1 or segment.shape[-1]!=3 or segment.shape[1]<512 or segment.shape[2]%16:
            raise ValueError('Decode one RGB tile with matching size; batch size must be 1')
        if previous_scroll.shape[1]==1: return (segment,)
        if segment.shape[2] < 768: raise ValueError('Expected at least 512 pixels plus 256 context pixels')
        if previous_scroll.shape[1]!=segment.shape[1]: raise ValueError('Tile height changed')
        segment = segment[:,:,256:]
        previous_scroll, segment = previous_scroll.cpu().float(), segment.cpu().float()
        if torch.equal(previous_scroll[:,:,-OVERLAP:],segment[:,:,:OVERLAP]):
            return (torch.cat((previous_scroll,segment[:,:,OVERLAP:]),2),)
        joined = stitch_plate(previous_scroll,segment)
        return (balance_join(joined,previous_scroll.shape[2]-OVERLAP+160),)
