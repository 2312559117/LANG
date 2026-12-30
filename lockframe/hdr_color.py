"""Source classification and the shared output policy for single/batch exports."""
from __future__ import annotations

from dataclasses import dataclass, replace

PQ = 'smpte2084'
HLG = 'arib-std-b67'
MODES = [('跟随原片', 'source'), ('HDR10 · PQ', 'hdr10'), ('HLG · HDR', 'hlg'), ('SDR · BT.709', 'sdr')]
MISSING = (None, '', 'unknown', 'unspecified', 'reserved')


def compatible_layer(video):
    """Read the actual compatibility ID. A filename or a 10-bit pixel format is insufficient."""
    video = dict(video)
    dv = plus = False
    config = None
    for item in video.get('side_data_list', ()):
        kind = str(item.get('side_data_type', '')).lower()
        if 'dovi' in kind or 'dolby vision' in kind:
            dv = True
            if 'dv_profile' in item:
                config = item
        if 'smpte2094' in kind.replace(' ', '') or 'hdr10+' in kind:
            plus = True
    transfer = video.get('color_transfer')
    if dv:
        config = config or {}
        profile, compat = (str(config.get(k, '')) for k in ('dv_profile', 'dv_bl_signal_compatibility_id'))
        target = {'4': HLG, '1': PQ}.get(compat)
        if (profile != '8' or not target or str(config.get('bl_present_flag', 1)) != '1'
                or str(config.get('el_present_flag', 0)) != '0'):
            raise ValueError('此杜比视界视频没有可确认的单层 HLG/PQ 兼容层。请先转成 HLG、HDR10 或 SDR 再导入。')
        if transfer not in MISSING and transfer != target:
            raise ValueError('杜比视界兼容层与色彩标记冲突，请先核对原片。')
        video['color_transfer'] = target
        for k, v in [('color_primaries', 'bt2020'), ('color_space', 'bt2020nc')]:
            if video.get(k) in MISSING:
                video[k] = v
        video['dynamic_hdr'] = 'Dolby Vision 8.' + compat
    elif plus:
        if transfer != PQ:
            raise ValueError('未确认 HDR10+ 的 PQ 基础层，请先转换素材。')
        video['dynamic_hdr'] = 'HDR10+'
    return video


def transfer_name(info):
    if getattr(info, 'canon_log3', False) and not info.hdr:
        return 'Canon Log 3'
    if not info.hdr and info.color_transfer in MISSING:
        from .camera import high_422
        if high_422(info):
            return '曲线未标注'
    return {PQ:'HDR10', HLG:'HLG'}.get(info.color_transfer, 'HDR' if info.hdr else 'SDR')


def clip_color(info):
    if not hasattr(info, 'bit_depth'):
        return '色彩信息未读取'
    kind = transfer_name(info)
    if info.dynamic_hdr:
        kind = f'{info.dynamic_hdr} / {kind}'
    if getattr(info, 'camera_model', '') == 'Canon EOS R8':
        kind = f'EOS R8 · {kind}'
    return f'{kind} · {color_detail(info)}' + (' · 色域未标注' if info.color_primaries in MISSING else '')


def badge(info):
    if not hasattr(info, 'color_transfer'):
        return ''
    if info.dynamic_hdr.startswith('Dolby'):
        return 'DV ' + info.dynamic_hdr.split()[-1]
    if getattr(info, 'canon_log3', False) and not info.hdr:
        return 'C-Log 3'
    if getattr(info, 'camera_model', '') == 'Canon EOS R8' and not info.hdr:
        return 'EOS R8'
    return info.dynamic_hdr or transfer_name(info)


def color_detail(info):
    if not hasattr(info, 'bit_depth'):
        return ''
    gamut = {'bt2020':'BT.2020','bt709':'BT.709'}.get(info.color_primaries, info.color_primaries)
    from .camera import high_422
    sampling = ' 4:2:2' if high_422(info) else ''
    return f'{info.bit_depth} 位{sampling}' + (f' · {gamut}' if gamut not in MISSING else '')


def output_label(info, mode):
    kind = {'hdr10':'HDR10', 'hlg':'HLG', 'sdr':'SDR'}.get(mode, transfer_name(info))
    depth = info.bit_depth if mode == 'source' else 8 if mode == 'sdr' else 10
    codec = 'HEVC' if depth > 8 else 'H.264'
    from .camera import high_422
    sampling = ' 4:2:2' if mode == 'source' and high_422(info) else ''
    return f'MP4 / {codec} {depth} 位{sampling} · {kind}'


def camera_hint(info, mode):
    from .camera import analysis_profile, high_422
    if mode == 'source' and high_422(info):
        if analysis_profile(info) in ('flat-422-v1', 'log-contrast-v1'):
            return '仅跟踪增强对比度。成片保留 4:2:2，使用 CPU 编码。Log 素材可在后期调色。'
        return '保留 4:2:2 采样，使用 CPU 编码。'
    return ''


def compatibility_note(info, mode):
    if not info.dynamic_hdr:
        from .camera import analysis_profile
        if mode != 'source' and analysis_profile(info) in ('flat-422-v1', 'log-contrast-v1'):
            return '此转换不含 Canon Log 3 还原。若拍摄时开启了 Log，建议选跟随原片，导出后再调色。'
        return ''
    return (f'{info.dynamic_hdr} 使用 {transfer_name(info)} 兼容层，输出为 '
            f'{output_label(info, mode)}，不会保留动态元数据。')


def linear_input(info, npl=100, display_size=None):
    # Explicit input tags also work for a verified 8.4 layer with incomplete MOV tags.
    p, t, m = info.color_primaries, info.color_transfer, info.color_space
    if info.hdr and (p in MISSING or m in MISSING or t not in (PQ, HLG)):
        raise ValueError('HDR颜色元数据不完整，无法进行色彩转换')
    p = 'bt709' if p in MISSING else p
    t = 'bt709' if t in MISSING else t
    m = 'bt709' if m in MISSING else m
    if (p not in ('bt709','bt2020','smpte170m','bt470bg','smpte432','smpte431')
            or t not in (PQ, HLG, 'bt709','smpte170m','iec61966-2-1','bt2020-10','bt2020-12','linear')
            or m not in ('bt709','bt2020nc','bt2020c','smpte170m','bt470bg','gbr')):
        raise ValueError('暂不支持此素材的色彩转换，请检查色域、传递函数和矩阵标记。')
    r = 'full' if info.color_range == 'pc' else 'limited'
    size = f'w={display_size[0]}:h={display_size[1]}:' if display_size else ''
    if display_size:
        # Clamp super-white/gamut excursions in nonlinear RGB before the EOTF.
        # Clipping *after* the scRGB conversion would lose wide-gamut colours.
        return (f'zscale={size}pin={p}:tin={t}:min={m}:rin={r}:t={t}:p={p}:m=gbr:r=full,'
                f'format=gbrp16le,zscale=t=linear:p=bt709:npl={npl},format=gbrpf32le')
    return f'zscale=pin={p}:tin={t}:min={m}:rin={r}:t=linear:p={p}:npl={npl},format=gbrpf32le'


@dataclass(frozen=True)
class ColorPlan:
    output: object
    pixel_format: str
    filters: str = ''


def color_plan(info, mode, input_format):
    if mode == 'source':
        return ColorPlan(info, input_format)
    if mode not in ('sdr','hlg','hdr10'):
        raise ValueError('未知输出色彩')
    hdr = mode != 'sdr'
    trc = {'sdr':'bt709', 'hlg':HLG, 'hdr10':PQ}[mode]
    fmt = 'yuv420p10le' if hdr else 'yuv420p'
    primaries, matrix = ('bt2020', 'bt2020nc') if hdr else ('bt709','bt709')
    same = (info.color_primaries, info.color_transfer, info.color_space) == (primaries, trc, matrix)
    out = replace(info, hdr=hdr, color_transfer=trc, color_space=matrix, bit_depth=10 if hdr else 8,
                  pixel_format=fmt, color_primaries=primaries, color_range='tv', dynamic_hdr='',
                  mastering_display=info.mastering_display if same and mode=='hdr10' else '',
                  content_light=info.content_light if same and mode=='hdr10' else '')
    # Preserve code values if there is nothing to transform. Never just relabel a transfer.
    if same and input_format == fmt and info.color_range == 'tv':
        return ColorPlan(out, fmt)
    npl = 203 if hdr and not info.hdr else 100
    vf = linear_input(info, npl)
    if not hdr and info.hdr:
        vf += ',tonemap=hable:desat=0'
    vf += f',zscale=p={primaries}:t={trc}:m={matrix}:r=limited:npl={npl}:dither=error_diffusion,format={fmt}'
    return ColorPlan(out, fmt, vf)
