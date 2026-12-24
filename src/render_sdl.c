// render_sdl.c - SDL2 SDL_Renderer backend for high_impact
// Version 0.1
//
// Draws everything through SDL's own 2D API (SDL_RenderGeometry), so the game
// depends only on SDL for graphics. SDL picks the GPU backend itself
// (Direct3D, Metal, OpenGL, Vulkan or a console backend, where available).
//
// Requires SDL 2.0.18 or newer (SDL_RenderGeometry) and the SDL platform
// (platform_sdl.c built with -DRENDER_SDL).
//
// Like the GL renderer, all textures live in one big atlas texture (with the
// same packing code). This lets a whole frame be drawn with very few
// SDL_RenderGeometry calls; a batch is only flushed when the blend mode
// changes, the buffer is full, a texture is created or updated, or at the end
// of the frame.
//
// Blend modes map to SDL's built-in modes, which match the GL blend funcs:
//   RENDER_BLEND_NORMAL  -> SDL_BLENDMODE_BLEND (src * a + dst * (1-a))
//   RENDER_BLEND_LIGHTER -> SDL_BLENDMODE_ADD   (src * a + dst)
//
// The frame is drawn into a target texture of the logical screen size (as
// computed by render_resize()), which is then copied to the window, centered.
// All textures use nearest-neighbour sampling.
//
// Not supported: post effects (RENDER_POST_CRT needs a shader); calls to
// render_set_post_effect() are accepted and ignored.

#include "SDL.h"

#include "engine.h"
#include "render.h"
#include "alloc.h"
#include "utils.h"
#include "platform.h"

#if !defined(RENDER_ATLAS_SIZE)
	#define RENDER_ATLAS_SIZE 64
#endif

#if !defined(RENDER_ATLAS_GRID)
	#define RENDER_ATLAS_GRID 32
#endif

#if !defined(RENDER_ATLAS_BORDER)
	#define RENDER_ATLAS_BORDER 0
#endif

#define RENDER_ATLAS_SIZE_PX (RENDER_ATLAS_SIZE * RENDER_ATLAS_GRID)

#if !defined(RENDER_BUFFER_CAPACITY)
	#define RENDER_BUFFER_CAPACITY 2048
#endif

typedef struct {
	vec2i_t offset;
	vec2i_t size;
} atlas_pos_t;

texture_t RENDER_NO_TEXTURE;

static SDL_Renderer *sdl_renderer;
static SDL_Texture *atlas_texture;
static SDL_Texture *backbuffer;
static vec2i_t screen_size;
static vec2i_t backbuffer_size;

static uint32_t atlas_map[RENDER_ATLAS_SIZE] = {0};
static atlas_pos_t textures[RENDER_TEXTURES_MAX];
static uint32_t textures_len = 0;

static render_blend_mode_t blend_mode = RENDER_BLEND_NORMAL;

static SDL_Vertex vertex_buffer[RENDER_BUFFER_CAPACITY * 4];
static int index_buffer[RENDER_BUFFER_CAPACITY * 6];
static uint32_t quad_buffer_len = 0;

static void render_flush(void);

static SDL_BlendMode sdl_blend_mode(render_blend_mode_t mode) {
	return mode == RENDER_BLEND_LIGHTER ? SDL_BLENDMODE_ADD : SDL_BLENDMODE_BLEND;
}

void render_backend_init(void) {
	sdl_renderer = platform_get_sdl_renderer();
	error_if(!sdl_renderer, "No SDL_Renderer available");

	// Atlas texture
	atlas_texture = SDL_CreateTexture(
		sdl_renderer, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STATIC,
		RENDER_ATLAS_SIZE_PX, RENDER_ATLAS_SIZE_PX
	);
	error_if(!atlas_texture, "Failed to create atlas texture: %s", SDL_GetError());
	SDL_SetTextureScaleMode(atlas_texture, SDL_ScaleModeNearest);
	SDL_SetTextureBlendMode(atlas_texture, sdl_blend_mode(blend_mode));

	// Clear the atlas, so unused areas are transparent
	rgba_t *clear_px = temp_alloc(sizeof(rgba_t) * RENDER_ATLAS_SIZE_PX);
	memset(clear_px, 0, sizeof(rgba_t) * RENDER_ATLAS_SIZE_PX);
	for (int y = 0; y < RENDER_ATLAS_SIZE_PX; y++) {
		SDL_Rect row = {0, y, RENDER_ATLAS_SIZE_PX, 1};
		SDL_UpdateTexture(atlas_texture, &row, clear_px, RENDER_ATLAS_SIZE_PX * sizeof(rgba_t));
	}
	temp_free(clear_px);

	// Index buffer; same winding as the GL renderer
	for (uint32_t i = 0, j = 0; i < RENDER_BUFFER_CAPACITY; i++, j += 4) {
		index_buffer[i * 6 + 0] = j + 3;
		index_buffer[i * 6 + 1] = j + 1;
		index_buffer[i * 6 + 2] = j + 0;
		index_buffer[i * 6 + 3] = j + 3;
		index_buffer[i * 6 + 4] = j + 2;
		index_buffer[i * 6 + 5] = j + 1;
	}

	// Create white texture
	rgba_t white_pixels[4] = {rgba_white(), rgba_white(), rgba_white(), rgba_white()};
	RENDER_NO_TEXTURE = texture_create(vec2i(2, 2), white_pixels);
}

void render_backend_cleanup(void) {
	if (backbuffer) {
		SDL_DestroyTexture(backbuffer);
		backbuffer = NULL;
	}
	if (atlas_texture) {
		SDL_DestroyTexture(atlas_texture);
		atlas_texture = NULL;
	}
}

void render_set_screen(vec2i_t size) {
	screen_size = size;

	if (backbuffer && backbuffer_size.x == size.x && backbuffer_size.y == size.y) {
		return;
	}
	if (backbuffer) {
		SDL_DestroyTexture(backbuffer);
	}

	backbuffer_size = size;
	backbuffer = SDL_CreateTexture(
		sdl_renderer, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_TARGET,
		max(backbuffer_size.x, 1), max(backbuffer_size.y, 1)
	);
	error_if(!backbuffer, "Failed to create backbuffer: %s", SDL_GetError());
	SDL_SetTextureScaleMode(backbuffer, SDL_ScaleModeNearest);
	SDL_SetTextureBlendMode(backbuffer, SDL_BLENDMODE_NONE);
}

void render_set_post_effect(render_post_effect_t post) {
	error_if(post < 0 || post > RENDER_POST_MAX, "Invalid post effect %d", post);
	// Post effects need shaders, which SDL_Renderer doesn't have. Ignored.
}

void render_frame_prepare(void) {
	SDL_SetRenderTarget(sdl_renderer, backbuffer);
	SDL_SetRenderDrawColor(sdl_renderer, 0, 0, 0, 255);
	SDL_RenderClear(sdl_renderer);
}

void render_frame_end(void) {
	render_flush();

	// Draw the backbuffer to the window, centered
	SDL_SetRenderTarget(sdl_renderer, NULL);
	SDL_SetRenderDrawColor(sdl_renderer, 0, 0, 0, 255);
	SDL_RenderClear(sdl_renderer);

	int out_w, out_h;
	SDL_GetRendererOutputSize(sdl_renderer, &out_w, &out_h);
	SDL_Rect dst = {
		(out_w - backbuffer_size.x) / 2,
		(out_h - backbuffer_size.y) / 2,
		backbuffer_size.x,
		backbuffer_size.y
	};
	SDL_RenderCopy(sdl_renderer, backbuffer, NULL, &dst);
}

static void render_flush(void) {
	if (quad_buffer_len == 0) {
		return;
	}

	SDL_SetTextureBlendMode(atlas_texture, sdl_blend_mode(blend_mode));
	SDL_RenderGeometry(
		sdl_renderer, atlas_texture,
		vertex_buffer, quad_buffer_len * 4,
		index_buffer, quad_buffer_len * 6
	);
	quad_buffer_len = 0;
}

void render_set_blend_mode(render_blend_mode_t new_mode) {
	if (new_mode == blend_mode) {
		return;
	}
	render_flush();
	blend_mode = new_mode;
}

void render_draw_quad(quadverts_t *quad, texture_t texture_handle) {
	error_if(texture_handle.index >= textures_len, "Invalid texture %d", texture_handle.index);
	atlas_pos_t *t = &textures[texture_handle.index];

	if (quad_buffer_len >= RENDER_BUFFER_CAPACITY) {
		render_flush();
	}

	SDL_Vertex *dst = &vertex_buffer[quad_buffer_len * 4];
	for (uint32_t i = 0; i < 4; i++) {
		vertex_t *v = &quad->vertices[i];
		dst[i].position.x = v->pos.x;
		dst[i].position.y = v->pos.y;
		dst[i].tex_coord.x = (v->uv.x + t->offset.x) * (1.0f / RENDER_ATLAS_SIZE_PX);
		dst[i].tex_coord.y = (v->uv.y + t->offset.y) * (1.0f / RENDER_ATLAS_SIZE_PX);
		dst[i].color.r = v->color.r;
		dst[i].color.g = v->color.g;
		dst[i].color.b = v->color.b;
		dst[i].color.a = v->color.a;
	}
	quad_buffer_len++;
}



// -----------------------------------------------------------------------------
// Textures; atlas packing is the same as in the GL renderer

texture_mark_t textures_mark(void) {
	return (texture_mark_t){.index = textures_len};
}

void textures_reset(texture_mark_t mark) {
	error_if(mark.index > textures_len, "Invalid texture reset mark %d >= %d", mark.index, textures_len);
	if (mark.index == textures_len) {
		return;
	}

	render_flush();

	textures_len = mark.index;
	clear(atlas_map);

	// Clear completely and recreate the default white texture
	if (textures_len == 0) {
		rgba_t white_pixels[4] = {rgba_white(), rgba_white(), rgba_white(), rgba_white()};
		RENDER_NO_TEXTURE = texture_create(vec2i(2, 2), white_pixels);
		return;
	}

	// Replay all texture grid insertions up to the reset len
	for (int i = 0; i < textures_len; i++) {
		uint32_t grid_x = (textures[i].offset.x - RENDER_ATLAS_BORDER) / RENDER_ATLAS_GRID;
		uint32_t grid_y = (textures[i].offset.y - RENDER_ATLAS_BORDER) / RENDER_ATLAS_GRID;
		uint32_t grid_width = (textures[i].size.x + RENDER_ATLAS_BORDER * 2 + RENDER_ATLAS_GRID - 1) / RENDER_ATLAS_GRID;
		uint32_t grid_height = (textures[i].size.y + RENDER_ATLAS_BORDER * 2 + RENDER_ATLAS_GRID - 1) / RENDER_ATLAS_GRID;
		for (uint32_t cx = grid_x; cx < grid_x + grid_width; cx++) {
			atlas_map[cx] = grid_y + grid_height;
		}
	}
}

texture_t texture_create(vec2i_t size, rgba_t *pixels) {
	error_if(textures_len >= RENDER_TEXTURES_MAX, "RENDER_TEXTURES_MAX reached");

	uint32_t bw = size.x + RENDER_ATLAS_BORDER * 2;
	uint32_t bh = size.y + RENDER_ATLAS_BORDER * 2;

	// Find a position in the atlas for this texture (with added border)
	uint32_t grid_width = (bw + RENDER_ATLAS_GRID - 1) / RENDER_ATLAS_GRID;
	uint32_t grid_height = (bh + RENDER_ATLAS_GRID - 1) / RENDER_ATLAS_GRID;
	uint32_t grid_x = 0;
	uint32_t grid_y = RENDER_ATLAS_SIZE - grid_height + 1;

	error_if(grid_width > RENDER_ATLAS_SIZE || grid_height > RENDER_ATLAS_SIZE, "Texture of size %dx%d doesn't fit in atlas", size.x, size.y);

	for (uint32_t cx = 0; cx < RENDER_ATLAS_SIZE - grid_width; cx++) {
		if (atlas_map[cx] >= grid_y) {
			continue;
		}

		uint32_t cy = atlas_map[cx];
		bool is_best = true;

		for (uint32_t bx = cx; bx < cx + grid_width; bx++) {
			if (atlas_map[bx] >= grid_y) {
				is_best = false;
				cx = bx;
				break;
			}
			if (atlas_map[bx] > cy) {
				cy = atlas_map[bx];
			}
		}
		if (is_best) {
			grid_y = cy;
			grid_x = cx;
		}
	}

	error_if(grid_y + grid_height > RENDER_ATLAS_SIZE, "Render atlas ran out of space for %dx%d texture", size.x, size.y);

	for (uint32_t cx = grid_x; cx < grid_x + grid_width; cx++) {
		atlas_map[cx] = grid_y + grid_height;
	}

	uint32_t x = grid_x * RENDER_ATLAS_GRID;
	uint32_t y = grid_y * RENDER_ATLAS_GRID;

	// Quads already in the buffer may sample this area of the atlas
	render_flush();

	if (size.x && size.y) {
		#if RENDER_ATLAS_BORDER > 0
			rgba_t *pb = temp_alloc(sizeof(rgba_t) * bw * bh);

			// Top border
			for (int32_t y = 0; y < RENDER_ATLAS_BORDER; y++) {
				memcpy(pb + bw * y + RENDER_ATLAS_BORDER, pixels, size.x * sizeof(rgba_t));
			}

			// Bottom border
			for (int32_t y = 0; y < RENDER_ATLAS_BORDER; y++) {
				memcpy(pb + bw * (bh - RENDER_ATLAS_BORDER + y) + RENDER_ATLAS_BORDER, pixels + size.x * (size.y-1), size.x * sizeof(rgba_t));
			}

			// Left border
			for (int32_t y = 0; y < bh; y++) {
				for (int32_t x = 0; x < RENDER_ATLAS_BORDER; x++) {
					pb[y * bw + x] = pixels[clamp(y-RENDER_ATLAS_BORDER, 0, size.y-1) * size.x];
				}
			}

			// Right border
			for (int32_t y = 0; y < bh; y++) {
				for (int32_t x = 0; x < RENDER_ATLAS_BORDER; x++) {
					pb[y * bw + x + bw - RENDER_ATLAS_BORDER] = pixels[size.x - 1 + clamp(y-RENDER_ATLAS_BORDER, 0, size.y-1) * size.x];
				}
			}

			// Texture
			for (int32_t y = 0; y < size.y; y++) {
				memcpy(pb + bw * (y + RENDER_ATLAS_BORDER) + RENDER_ATLAS_BORDER, pixels + size.x * y, size.x * sizeof(rgba_t));
			}

			SDL_Rect rect = {x, y, bw, bh};
			SDL_UpdateTexture(atlas_texture, &rect, pb, bw * sizeof(rgba_t));
			temp_free(pb);
		#else
			SDL_Rect rect = {x, y, bw, bh};
			SDL_UpdateTexture(atlas_texture, &rect, pixels, bw * sizeof(rgba_t));
		#endif
	}

	texture_t texture_handle = {.index = textures_len};
	textures_len++;
	textures[texture_handle.index] = (atlas_pos_t){.offset = {x + RENDER_ATLAS_BORDER, y + RENDER_ATLAS_BORDER}, .size = size};

	return texture_handle;
}

void texture_replace_pixels(texture_t texture_handle, vec2i_t size, rgba_t *pixels) {
	error_if(texture_handle.index >= textures_len, "Invalid texture %d", texture_handle.index);

	atlas_pos_t *t = &textures[texture_handle.index];
	error_if(t->size.x < size.x || t->size.y < size.y, "Cannot replace %dx%d pixels of %dx%d texture", size.x, size.y, t->size.x, t->size.y);

	if (size.x == 0 || size.y == 0) {
		return;
	}

	render_flush();
	SDL_Rect rect = {t->offset.x, t->offset.y, size.x, size.y};
	SDL_UpdateTexture(atlas_texture, &rect, pixels, size.x * sizeof(rgba_t));
}
