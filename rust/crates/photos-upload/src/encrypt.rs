//! Encrypting a file's contents a few chunks at a time, so a file of any size
//! is never held in memory.

use std::io::{self, Read};

use ente_core::{
    b64,
    crypto::{
        Header, Key,
        hash::HashState,
        stream::{ABYTES, DECRYPTION_CHUNK_SIZE, Decryptor, ENCRYPTION_CHUNK_SIZE, Encryptor},
    },
};

use crate::{error::Error, metadata::HASH_BYTES};

/// Reads `size` bytes and yields them encrypted. Each chunk is decrypted again
/// and compared before it's handed out, to catch bit flips in memory.
pub struct EncryptingReader<R> {
    reader: R,
    size: u64,
    chunks_left: u64,
    encryptor: Encryptor,
    verifier: Decryptor,
    expected: Option<(HashState, String)>,
}

impl<R: Read> EncryptingReader<R> {
    /// `hash` is the base64 content hash the bytes read must have, where it's
    /// known. The last chunk fails with [`Error::Changed`] when they don't, or
    /// when there are more than `size`.
    pub fn new(reader: R, size: u64, hash: Option<String>, key: &Key) -> Result<Self, Error> {
        let encryptor = Encryptor::new(key);
        let verifier = Decryptor::new(encryptor.header(), key);
        let expected = match hash {
            Some(hash) => Some((HashState::new(Some(HASH_BYTES), None)?, hash)),
            None => None,
        };
        Ok(Self {
            reader,
            size,
            chunks_left: chunk_count(size),
            encryptor,
            verifier,
            expected,
        })
    }

    pub fn header(&self) -> Header {
        *self.encryptor.header()
    }

    pub fn chunk_count(&self) -> u64 {
        chunk_count(self.size)
    }

    /// The size of everything this yields.
    pub fn encrypted_size(&self) -> u64 {
        self.size + self.chunk_count() * ABYTES as u64
    }

    /// The next `count` chunks encrypted, or as many as are left.
    pub fn next_chunks(&mut self, count: u64) -> Result<Vec<u8>, Error> {
        let count = count.min(self.chunks_left);
        let capacity = count * DECRYPTION_CHUNK_SIZE as u64;
        let mut encrypted =
            Vec::with_capacity(usize::try_from(capacity).map_err(io::Error::other)?);
        for _ in 0..count {
            encrypted.extend(self.next_chunk()?);
        }
        Ok(encrypted)
    }

    fn next_chunk(&mut self) -> Result<Vec<u8>, Error> {
        let is_last = self.chunks_left == 1;
        let length = if is_last {
            self.size - (self.chunk_count() - 1) * ENCRYPTION_CHUNK_SIZE as u64
        } else {
            ENCRYPTION_CHUNK_SIZE as u64
        };
        let mut plain = Vec::with_capacity(ENCRYPTION_CHUNK_SIZE + ABYTES);
        // One byte more at the end shows whether the file has grown.
        let limit = length + u64::from(is_last);
        if (&mut self.reader).take(limit).read_to_end(&mut plain)? as u64 != length {
            return Err(Error::Changed);
        }
        let encrypted = self.encryptor.push(&plain, is_last)?;
        verify(&mut self.verifier, &encrypted, &plain)?;
        self.chunks_left -= 1;
        if let Some((state, _)) = &mut self.expected {
            state.update(&plain);
        }
        if is_last
            && let Some((state, hash)) = self.expected.take()
            && b64::encode(&state.finalize()) != hash
        {
            return Err(Error::Changed);
        }
        Ok(encrypted)
    }
}

/// An empty file is still one (empty) chunk.
fn chunk_count(size: u64) -> u64 {
    size.div_ceil(ENCRYPTION_CHUNK_SIZE as u64).max(1)
}

fn verify(verifier: &mut Decryptor, encrypted: &[u8], plain: &[u8]) -> Result<(), Error> {
    match verifier.pull(encrypted) {
        Ok((decrypted, _)) if decrypted == plain => Ok(()),
        Ok(_) | Err(_) => Err(Error::Corrupted),
    }
}

/// Reads a file of `size` bytes whose content hash is `hash`, failing with
/// [`Error::Changed`] when it has become something else.
pub fn read_unchanged(reader: impl Read, size: u64, hash: &str) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::with_capacity(usize::try_from(size).map_err(io::Error::other)?);
    // One byte more shows whether the file has grown.
    reader.take(size + 1).read_to_end(&mut bytes)?;
    if crate::metadata::hash_reader(bytes.as_slice())? != hash {
        return Err(Error::Changed);
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use ente_core::crypto::stream;

    use super::*;
    use crate::metadata::hash_reader;

    const CHUNK: usize = ENCRYPTION_CHUNK_SIZE;

    fn bytes(size: usize) -> Vec<u8> {
        (0..size).map(|index| (index % 251) as u8).collect()
    }

    #[test]
    fn round_trips_at_the_size_it_promises() -> Result<(), Error> {
        for size in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK] {
            let plain = bytes(size);
            let key = Key::generate();
            let hash = hash_reader(plain.as_slice())?;
            let mut reader =
                EncryptingReader::new(plain.as_slice(), size as u64, Some(hash), &key)?;
            let mut encrypted = reader.next_chunks(1)?;
            encrypted.extend(reader.next_chunks(5)?);
            assert!(reader.next_chunks(5)?.is_empty());
            assert_eq!(encrypted.len() as u64, reader.encrypted_size());
            assert!(stream::validate_sizes(size, encrypted.len()));
            let decrypted = stream::decrypt_file_data(&encrypted, &reader.header(), &key)?;
            assert!(decrypted == plain, "{size} bytes");
        }
        Ok(())
    }

    #[test]
    fn verification_catches_corrupted_chunks() -> Result<(), Error> {
        let key = Key::generate();
        let plain = bytes(1000);
        let mut encryptor = Encryptor::new(&key);
        let verifier = || Decryptor::new(encryptor.header(), &key);
        let (mut flipped, mut mismatched) = (verifier(), verifier());
        let mut encrypted = encryptor.push(&plain, true)?;

        let mut other = plain.clone();
        other[500] ^= 1;
        let mismatch = verify(&mut mismatched, &encrypted, &other);
        assert!(matches!(mismatch, Err(Error::Corrupted)));

        encrypted[500] ^= 1;
        let flip = verify(&mut flipped, &encrypted, &plain);
        assert!(matches!(flip, Err(Error::Corrupted)));
        Ok(())
    }

    #[test]
    fn notices_files_that_change_while_read() -> Result<(), Error> {
        let key = Key::generate();
        let hash = hash_reader(b"before".as_slice())?;
        for now in [b"afterr".as_slice(), b"bef", b"before and more"] {
            let mut reader = EncryptingReader::new(now, 6, Some(hash.clone()), &key)?;
            assert!(matches!(reader.next_chunks(1), Err(Error::Changed)));
            assert!(matches!(read_unchanged(now, 6, &hash), Err(Error::Changed)));
        }
        assert_eq!(read_unchanged(b"before".as_slice(), 6, &hash)?, b"before");
        Ok(())
    }
}
