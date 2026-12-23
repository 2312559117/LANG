"""Small Windows-only D3D11 presenter. FP16 flip-model buffers are linear scRGB.

Keep all COM calls on the Qt GUI thread. No hooks, installed runtime, shader
compiler or global display changes. An SDR desktop must use the SDR path.
"""
import ctypes as C
import sys
import uuid

import numpy as np

_PTR, _UINT, _LONG = C.c_void_p, C.c_uint32, C.c_int32
_REF = C.POINTER(_PTR)


class _Desc(C.Structure):
    _fields_ = [('width', _UINT), ('height', _UINT), ('hz_num', _UINT), ('hz_den', _UINT),
                ('format', _UINT), ('scan', _UINT), ('scale', _UINT), ('samples', _UINT),
                ('quality', _UINT), ('usage', _UINT), ('count', _UINT), ('hwnd', _PTR),
                ('windowed', _LONG), ('effect', _UINT), ('flags', _UINT)]


class _Output(C.Structure):
    _fields_ = [('name', C.c_wchar * 32), ('desktop', _LONG * 4), ('attached', _LONG),
                ('rotation', _UINT), ('monitor', _PTR), ('bits', _UINT), ('colorspace', _UINT),
                ('coordinates', C.c_float * 8), ('minimum', C.c_float),
                ('peak', C.c_float), ('full_white', C.c_float)]


def _guid(value):
    return C.create_string_buffer(uuid.UUID(value).bytes_le, 16)


def _method(obj, index, result, *args):
    if not obj:
        raise OSError('DXGI 对象不可用')
    vtable = C.cast(obj, C.POINTER(C.POINTER(_PTR))).contents
    return C.WINFUNCTYPE(result, _PTR, *args)(vtable[index])


def _ok(hr):
    if hr < 0:
        raise OSError(f'D3D11 错误 0x{hr & 0xffffffff:08x}')


def _release(obj):
    if obj:
        _method(obj, 2, _UINT)(obj)
        obj.value = None


class Presenter:
    """D3D11CreateDeviceAndSwapChain, DXGI_FORMAT_R16G16B16A16_FLOAT, FLIP_DISCARD."""
    def __init__(self, hwnd, width, height):
        if sys.platform != 'win32':
            raise OSError('需要 Windows HDR')
        self.swap, self.device, self.context = _PTR(), _PTR(), _PTR()
        self.size = (width, height)
        self.dll = C.WinDLL('d3d11.dll', winmode=0x800)
        create = self.dll.D3D11CreateDeviceAndSwapChain
        create.restype = _LONG
        create.argtypes = [_PTR, _UINT, _PTR, _UINT, _PTR, _UINT, _UINT, C.POINTER(_Desc),
                           _REF, _REF, _PTR, _REF]
        desc = _Desc(width, height, 0, 1, 10, 0, 0, 1, 0, 0x20, 2, hwnd, 1, 4, 0)
        try:
            _ok(create(None, 1, None, 0x20, None, 0, 7, C.byref(desc), C.byref(self.swap),
                       C.byref(self.device), None, C.byref(self.context)))
        except Exception:
            self.close()
            raise

    def hdr_active(self):
        # IDXGISwapChain::GetContainingOutput, QueryInterface(IDXGIOutput6), GetDesc1
        base, obj, desc = _PTR(), _PTR(), _Output()
        iid = _guid('068346e8-aaec-4b84-add7-137f513f77a1')
        try:
            _ok(_method(self.swap, 15, _LONG, _REF)(self.swap, C.byref(base)))
            _ok(_method(base, 0, _LONG, _PTR, _REF)(base, iid, C.byref(obj)))
            _ok(_method(obj, 27, _LONG, C.POINTER(_Output))(obj, C.byref(desc)))
            return bool(desc.attached and desc.colorspace == 12)  # RGB_FULL_G2084_NONE_P2020
        finally:
            _release(obj)
            _release(base)

    def present(self, rgba):
        if rgba.dtype != np.float16 or not rgba.flags.c_contiguous or rgba.shape != self.size[::-1]+(4,):
            raise ValueError('HDR 画面格式错误')
        texture = _PTR()
        iid = _guid('6f15aaf2-d208-4e89-9ab4-489535d34f9c')  # ID3D11Texture2D
        try:
            _ok(_method(self.swap, 9, _LONG, _UINT, _PTR, _REF)(self.swap, 0, iid, C.byref(texture)))
            # ID3D11DeviceContext::UpdateSubresource copies from client memory before returning.
            _method(self.context, 48, None, _PTR, _UINT, _PTR, _PTR, _UINT, _UINT)(
                self.context, texture, 0, None, rgba.ctypes.data, rgba.strides[0], 0)
        finally:
            _release(texture)
        _ok(_method(self.swap, 8, _LONG, _UINT, _UINT)(self.swap, 0, 0))

    def close(self):
        for item in (self.swap, self.context, self.device):
            _release(item)
