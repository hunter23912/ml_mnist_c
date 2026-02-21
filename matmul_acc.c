#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t u32;
typedef float f32;

typedef struct {
  u32 rows, cols;

  // row-major
  f32* data;
} matrix;

f32 mat_sum0(const matrix* mat) {
  f32 sum = 0.0f;

  for (u32 row = 0; row < mat->rows; row++) {
    for (u32 col = 0; col < mat->cols; col++) {
      sum += mat->data[col + row * mat->cols];
    }
  }
  return sum;
}

f32 mat_sum1(const matrix* mat) {
  f32 sum = 0.0f;

  for (u32 col = 0; col < mat->cols; col++) {
    for (u32 row = 0; row < mat->rows; row++) {
      sum += mat->data[col + row * mat->cols];
    }
  }
  return sum;
}

void mat_mul(matrix* out, const matrix* a, const matrix* b) {
  out->rows = a->rows;
  out->cols = b->cols;

  memset(out->data, 0, sizeof(f32) * out->rows * out->cols);

  for (u32 i = 0; i < out->rows; i++) {
    for (u32 k = 0; k < a->cols; k++) {
      for (u32 j = 0; j < out->cols; j++) {
        out->data[j + i * out->cols] += a->data[k + i * a->cols] * b->data[j + k * b->cols];
      }
    }
  }
}

#define SIZE 1024

int main(void) {
  matrix a = {SIZE, SIZE};
  a.data = (f32*)malloc(SIZE * SIZE * sizeof(f32));
  matrix b = {SIZE, SIZE};
  b.data = (f32*)malloc(SIZE * SIZE * sizeof(f32));
  matrix c = {SIZE, SIZE};
  c.data = (f32*)malloc(SIZE * SIZE * sizeof(f32));

  for (u32 i = 0; i < SIZE * SIZE; i++) {
    a.data[i] = (f32)rand() / (f32)RAND_MAX;
  }
  for (u32 i = 0; i < SIZE * SIZE; i++) {
    b.data[i] = (f32)rand() / (f32)RAND_MAX;
  }

  mat_mul(&c, &a, &b);

  f32 s = mat_sum0(&c);
  printf("%f\n", s);

  free(a.data);
  free(b.data);
  free(c.data);
  return 0;
}
