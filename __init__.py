from pathlib import Path
import re

import folder_paths
import numpy as np
import torch
from PIL import Image


STORY = '''Dawn above a mountain observatory, a copper telescope, blue ridges dissolving into a cloud bank at the bottom.
Continue through those clouds into a pine forest. A narrow silver stream exits at bottom center.
Follow the stream through a mossy gorge. A waterfall drops into white spray filling the bottom edge.
The spray clears over a small fishing port at dusk. Amber lights reflect in dark water below.
Reflected lights become glowing plankton in a quiet deep blue bay. A single small boat closes the journey.'''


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
                if not name and im.width == size[0] and im.height < size[1] and (size[1]-im.height)%step == 0:
                    break
        except OSError:
            if name: raise
    raise ValueError(f'Need {series}_*.png of size {size}. Run the preceding stage or select a file manually.')


class Plan:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':{'vae':('VAE',),'stage':('INT',{'default':1,'min':1,'max':128}),
            'series':('STRING',{'default':'journey'}),'previous':('STRING',{'default':''}),
            'width':('INT',{'default':1280,'min':512,'max':4096,'step':16}),
            'height':('INT',{'default':720,'min':512,'max':4096,'step':16}),
            'style':('STRING',{'multiline':True,'default':'Continuous cinematic landscape, natural color, atmospheric depth, no borders or text.'}),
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
        step = height-256
        old = previous_file(series,previous.strip(),(width,height+(stage-2)*step),step)
        canvas = old[:,-48:].mean((1,2),keepdim=True).expand(1,height,width,3).clone()
        canvas[:,:256] = old[:,-256:]
        mask = ((torch.arange(height)[:,None]-88)/112).clamp(0,1).expand(height,width).contiguous()
        return {'samples':vae.encode(canvas),'noise_mask':mask[None]},old,prompt,series


OVERLAP = 256
def stitch_plate(old, new):
    # Minimum-error path through the partially denoised overlap, at quarter resolution.
    a = old[:,-OVERLAP:]
    b = new[:,:OVERLAP]
    def pool(t):
        return torch.nn.functional.avg_pool2d(t.permute(0,3,1,2),4)[0]
    aa, bb = pool(a), pool(b)
    # Match small local exposure shifts only; taper to untouched pixels below the overlap.
    offset = (aa[:,29:45]-bb[:,29:45]).mean(1,keepdim=True).clamp(-0.065,0.065)
    offset = torch.nn.functional.avg_pool2d(offset[None],(1,45),1,(0,22),count_include_pad=False)
    offset = torch.nn.functional.interpolate(offset,size=(1,new.shape[2]),mode='bilinear',align_corners=False).permute(0,2,3,1)
    falloff = ((352-torch.arange(new.shape[1]))/166).clamp(0,1)
    new = (new+offset*falloff[None,:,None,None]).clamp(0,1)
    b = new[:,:OVERLAP]
    bb = pool(b)
    cost = (aa-bb).abs().mean(0)
    for t in (aa,bb):
        cost += 0.45 * sum(g.abs().mean(0) for g in torch.gradient(t,dim=(1,2)))
    cost = cost[31:55].numpy() + 0.00045*(np.arange(24)[:,None]-9)**2
    back = np.zeros(cost.shape, dtype=np.int32)
    for x in range(1,cost.shape[1]):
        p = np.pad(cost[:,x-1],1,constant_values=np.inf)
        options = np.stack([p[:-2]+0.006,p[1:-1],p[2:]+0.006])
        back[:,x] = options.argmin(0)-1
        cost[:,x] += options.min(0)
    path = [int(cost[:,-1].argmin())]
    for x in range(cost.shape[1]-1,0,-1):
        path.append(path[-1]+back[path[-1],x])
    seam = torch.nn.functional.interpolate(torch.tensor(path[::-1],dtype=torch.float32)[None,None],size=new.shape[2],mode='linear',align_corners=False)[0,0]*4+126
    delta = torch.arange(OVERLAP)[:,None]-seam
    # Blend broad colour gradients more slowly than fine detail to avoid double contours.
    def ramp(radius):
        t = (delta/(2*radius)+0.5).clamp(0,1)
        return (t*t*(3-2*t))[None,:,:,None]
    low = torch.nn.functional.interpolate((bb-aa)[None],scale_factor=4,mode='bilinear',align_corners=False).permute(0,2,3,1)
    low = torch.nn.functional.avg_pool2d(low.permute(0,3,1,2),25,1,12,count_include_pad=False).permute(0,2,3,1)
    mixed = torch.lerp(a,b,ramp(10)) + low*(ramp(38)-ramp(10))
    return torch.cat([old[:,:-OVERLAP],mixed.clamp(0,1),new[:,OVERLAP:]],1)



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
        if previous_scroll.shape[2]!=segment.shape[2]: raise ValueError('Tile width changed')
        return (stitch_plate(previous_scroll.cpu().float(),segment.cpu().float()),)


NODE_CLASS_MAPPINGS = {'ScrollWeaverPlan':Plan,'ScrollWeaverJoin':Join}
NODE_DISPLAY_NAME_MAPPINGS = {'ScrollWeaverPlan':'ScrollWeaver · 分段计划','ScrollWeaverJoin':'ScrollWeaver · 智能拼接'}

from . import horizontal

NODE_CLASS_MAPPINGS.update({'ScrollWeaverRightPlan': horizontal.Plan, 'ScrollWeaverRightJoin': horizontal.Join})
NODE_DISPLAY_NAME_MAPPINGS.update({'ScrollWeaverRightPlan':'ScrollWeaver · 横卷向右续画','ScrollWeaverRightJoin':'ScrollWeaver · 横卷智能拼接'})
